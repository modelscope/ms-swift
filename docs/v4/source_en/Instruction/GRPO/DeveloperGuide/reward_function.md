# Reward Function
## Custom Reward Function
The reward function takes as arguments (via kwargs) the model-generated completions, other columns from the dataset, and the training state, and calculates a reward score. The [trainer state](https://huggingface.co/docs/transformers/main/main_classes/callback#transformers.TrainerState) includes information such as the current training step.

Note: The columns related to model input (such as query and response) are converted to the messages key. The original assistant response in the dataset will be discarded, so please use extra columns if you wish to retain it.
The relevant column names for processing can be found in the [document](../../../Customization/Custom-dataset.md)

Below is an example illustrating how to implement a simple length-based reward function. This function assigns a reward of 1.0 if the length of the generated completion exceeds 1024, and 0.0 otherwise.

```python
from swift.rewards import ORM, orms
class DummyLengthRewardFunction(ORM):
    def __call__(self, completions, **kwargs):
        return [1.0 if len(completion) > 1024 else 0.0 for completion in completions]

orms['dummy']= DummyLengthRewardFunction
```

**Accessing Other Columns in the Dataset**
For example, if the reward function needs to access the solution column from the dataset, as well as the current training step and the total number of steps for calculation, there are two ways to retrieve these values:


Explicitly define the column name in the __call__ parameters:
```python
    def __call__(self, completions, solution, trainer_state, **kwargs):
        print(solution)
        global_step = trainer_state.global_step
        max_steps = trainer_state.max_steps
        ...
```

Retrieve it from kwargs:
```python
    def __call__(self, completions, **kwargs):
        solution = kwargs.get('solution')
        trainer_state = kwargs.get('trainer_state')
        global_step = trainer_state.global_step
        max_steps = trainer_state.max_steps
        ...
```

**Using Custom Reward Functions**

You can add the reward function in [plugin program](https://github.com/modelscope/ms-swift/blob/main/examples/v4/train/grpo/plugin/plugin.py), register it using the parameter `--external_plugins examples/train/grpo/plugin/plugin.py`, and specify it via the `reward_funcs` parameter.

For execution scripts, refer to [here](https://github.com/modelscope/ms-swift/blob/main/examples/v4/train/grpo/plugin/run_external_reward_func.sh).

## Async Reward Functions

For reward functions involving I/O operations (such as API calls, database queries, etc.), you can use asynchronous (async) reward functions to improve performance. Async reward functions are executed in parallel using `asyncio.gather`, which can significantly speed up reward computation.

```python
from swift.rewards import AsyncORM, orms
import asyncio

class AsyncAPIReward(AsyncORM):
    async def __call__(self, completions, **kwargs):
        import aiohttp

        async def score_single(session, text):
            async with session.post(
                'https://api.example.com/score',
                json={'text': text}
            ) as resp:
                result = await resp.json()
                return result['score']

        async with aiohttp.ClientSession() as session:
            # Use asyncio.gather to send all requests in parallel
            tasks = [score_single(session, c) for c in completions]
            rewards = await asyncio.gather(*tasks)
            return list(rewards)

orms['async_api'] = AsyncAPIReward
```

Swift supports using both synchronous and asynchronous reward functions simultaneously. The trainer automatically detects the type of reward function:
- Synchronous reward functions are executed sequentially
- Asynchronous reward functions are executed in parallel using `asyncio.gather`

The [plugin](https://github.com/modelscope/ms-swift/blob/main/examples/v4/train/grpo/plugin/plugin.py) file provides an example of a generative reward model (async_genrm) that calls the `swift deploy` service.

## Built-in Reward Functions
Swift includes the following rule-based reward functions (code can be found in swift/rewards/orm.py).

| Reward Function | Paper |
|----------------|----------------------------------------------------------------------------|
| accuracy       | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL](https://arxiv.org/abs/2501.12948) |
| format         | Same as above |
| cosine         | [Demystifying Long Chain-of-Thought Reasoning in LLMs](https://arxiv.org/abs/2502.03373) |
| repetition     | Same as above |
| soft_overlong  | [Decoupled Clip and Dynamic sAmpling Policy Optimization (DAPO)](https://arxiv.org/abs/2503.14476) |
| grounding_iou  | — |

### 1. **accuracy**

This function compares the model's generated output with the solution column in the dataset to calculate an accuracy score. If the generated output matches the reference answer, the score is 1.0; otherwise, it is 0.0.

Note: This reward function uses the `math_verify` library to parse the generated output and the solution, which may only be applicable to specific mathematical datasets.

### 2. **format**

The paper uses the following system prompt to require the model to return responses in a fixed format:
```
A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>
```

This function checks whether the model generates text in the format `<think>think content</think><answer>answer content</answer>`. If the generated text meets the format requirements, the score is 1.0; otherwise, it is 0.0.

### 3. **cosine**

The paper found that using only the accuracy reward function for training could lead to excessively long generated outputs, thereby affecting training effectiveness. The cosine reward function optimizes the training process by controlling the length of the model's outputs:

- For texts with correct answers, the reward decreases as the length increases, encouraging the model to generate concise responses.
- For texts with incorrect answers, the reward increases as the length increases, encouraging the model to think more deeply.

A cosine function is used to smoothly adjust the reward value, ensuring the changes remain within a reasonable range. The parameters of the cosine function include the length of the generated text, the maximum length limit, and the minimum and maximum reward values.

Length is counted in generated tokens across all rollout turns. When the total exceeds `cosine_max_len`, the reward stays at the configured maximum-length value for the answer's correctness.

Parameters:
- cosine_min_len_value_wrong (default: -0.5): The reward value for the minimum length when the answer is incorrect.
- cosine_max_len_value_wrong (default: 0.0): The reward value for the maximum length when the answer is incorrect.
- cosine_min_len_value_correct (default: 1.0): The reward value for the minimum length when the answer is correct.
- cosine_max_len_value_correct (default: 0.5): The reward value for the maximum length when the answer is correct.
- cosine_max_len (default equals the model's maximum generation length): The maximum length limit for the generated text.

### 4. **repetition**

Penalizes repetitive content in the model's generated text by detecting repeated n-gram patterns and applying corresponding penalties.

The function splits the generated text into words and extracts n-grams of a specified size (default: 3-grams). By calculating the ratio of unique n-grams to the total number of n-grams, it determines the repetition rate. If the repetition rate is high, a larger negative reward (penalty) is applied. The penalty value is calculated based on the repetition rate and the maximum penalty value (default: -1.0).

Parameters:
- repetition_n_grams (default: 3): The size of n-grams used to detect repetition.
- repetition_max_penalty (default: -1.0): The maximum penalty value, controlling the penalty strength.

### 5. **soft overlong punishment**
Defines a length penalty interval. Within this interval, a linear penalty in the range [-1, 0] is applied.

Length is counted in generated tokens across all rollout turns. When the total exceeds `soft_max_length`, the penalty stays at -1.

Parameters:
- soft_max_length: L_max in the paper, the model's maximum generation length, defaulting to max_completion_length.
- soft_cache_length: L_cache in the paper, controlling the length penalty interval, which is [soft_max_length - soft_cache_length, soft_max_length].

### 6. **grounding_iou**

Scores object grounding by IoU between the predicted boxes and the ground-truth boxes.

Predicted boxes are read from the completion in any of these forms:
- `[{"bbox_2d": [x1, y1, x2, y2], "label": "cat"}]`, the native Qwen2.5-VL / Qwen3-VL output
- `{"bbox_2d": [x1, y1, x2, y2]}`
- `[x1, y1, x2, y2]`, including inside surrounding prose or a ```json fence

Ground truth comes from a `solution` column holding numeric boxes, either as a JSON string (`'[[x1, y1, x2, y2], ...]'`) or as an already-parsed list.

Predicted and ground-truth boxes are matched one-to-one by optimal assignment (`scipy.optimize.linear_sum_assignment`), and the reward is `sum(matched IoU) / max(#pred, #gt)`. The denominator charges extra predictions and missed objects alike, so emitting more boxes cannot raise the reward.

**Coordinate system.** The reward does not convert units, so `solution` must use the coordinate system the model answers in. That is set by the template's `norm_bbox`:

| Model | norm_bbox | Box coordinates |
|-------|-----------|-----------------|
| Qwen2.5-VL | none | pixels of the resized image, i.e. after `qwen_vl_utils.fetch_image` |
| Qwen3-VL / Qwen3.5 | norm1000 | integers in 0-1000 |

For Qwen2.5-VL, original-image pixel annotations do not line up: `fetch_image` resizes the image before the model sees it, and the model answers in that resized space. Mixing the two coordinate systems lowers the reward instead of raising an error. See the [multimodal GRPO best practice](../../../BestPractices/GRPO-Multi-Modal-Training.md) for a dataset example.

**Empty and invalid values.** `[]` means "no object": it scores 1.0 against an empty prediction and 0.0 against any box. A `solution` that is not a box list at all scores 0.0 rather than being parsed as a prediction. That covers invalid JSON, a box without four finite numbers, and text such as `<bbox><bbox>` copied from the response, so a `solution` column that mirrors the response cannot reward itself.

## Notes

If a model needs to be loaded in the reward function, the training DeepSpeed plugin (transformers logic) will be used by default. Under Zero3, this may cause the model to fail to perform inference properly. Refer to this [issue](https://github.com/modelscope/ms-swift/issues/4580) to skip the DeepSpeed initialization environment.
