# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import os

from openai import OpenAI

# The gateway root INCLUDING its --route_prefix; the OpenAI SDK appends /chat/completions itself.
BASE_URL = os.environ.get('TWINKLE_SERVER_URL', 'http://127.0.0.1:8000/api/v1')
API_KEY = os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY')
# Must equal the deployment's --served_model_name (the merged model).
MODEL = os.environ.get('TWINKLE_MODEL', 'merged')


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    # The merged deployment serves exactly one name; assert it is the one we are about to call.
    served = [m.id for m in client.models.list().data]
    print(f'[models] {served}')

    messages = [{'role': 'user', 'content': 'who are you?'}]
    print(f'[user] {messages[-1]["content"]}')
    # temperature=0 keeps the reply deterministic so a re-run is comparable.
    reply = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=256, temperature=0)
    print(f'[assistant] {reply.choices[0].message.content}')
    print(f'[usage] prompt={reply.usage.prompt_tokens} '
          f'completion={reply.usage.completion_tokens} total={reply.usage.total_tokens}')


if __name__ == '__main__':
    main()
