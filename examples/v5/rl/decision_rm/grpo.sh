# Step 2: GRPO with the decision RM of train.sh as the outcome reward.
#
# A decision RM is a SCALAR reward: one frozen forward model on its own DeviceGroup, exactly like a
# seq_cls RM. It cannot reuse the policy sampler -- a decision head reads a forward, and no sampler
# engine has a decision pooler for this family -- so it always gets its own reward_<i> group.
#
# Two things are specific to decision, both carried by the template:
#   --orm_task_type decision   loads the family's readout head instead of a classification head;
#   --orm_template decision_rm builds the question record from each scored trajectory and folds the
#                              head's option distribution into one reward (rm_template.py).
# Without --orm_template the family's own decision template is used, which reads kinds/questions/
# options from dataset columns a trajectory does not carry -- it raises rather than guessing.
#
# --orm_adapters points at train.sh's checkpoint: the trained LoRA carries the readout head beside
# it and is restored through the attached-head channel. Under --mode remote the adapter is required
# (the served forward needs a training handle); the task_forward families -- OmniJev / Kev / Thx02 /
# H2O / D3 -- replace the whole forward instead of attaching a head and are refused there.
#
# The RM's cards are its own: --orm_parallel_spec sizes that group independently of the policy.
export USE_SWIFT_V5=1
RM_MODEL=${RM_MODEL:-Qwen/Qwen3.5-4B}
# train.sh builds the head under generic_decision, which declares no models/architectures and so is
# never auto-matched: without --orm_model_type the RM loads as its plain causal-LM family, carries no
# task_head, and the first forward_only refuses the decision readout.
RM_MODEL_TYPE=${RM_MODEL_TYPE:-generic_decision}
RM_ADAPTER=${RM_ADAPTER:-$(find output/decision_rm -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1)}
: "${RM_ADAPTER:?no RM checkpoint found under output/decision_rm -- run train.sh first, or set RM_ADAPTER}"

swift rl \
    --rlhf_type grpo \
    --mode ray \
    --model Qwen/Qwen3.5-4B \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --dataset 'swift/self-cognition#1000' \
    --external_plugins rm_template.py \
    --orm "$RM_MODEL" \
    --orm_adapters "$RM_ADAPTER" \
    --orm_model_type "$RM_MODEL_TYPE" \
    --orm_task_type decision \
    --orm_template decision_rm \
    --orm_parallel_spec dp1 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --num_generations 4 \
    --max_completion_length 512 \
    --max_length 4096 \
    --learning_rate 1e-5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --max_steps 50 \
    --save_steps 25 \
    --log_completions true \
    --report_to none \
    --output_dir output/decision_grpo
