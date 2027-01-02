# Copyright (c) ModelScope Contributors. All rights reserved.
"""The episode-end plugin of coding.sh: when an episode ends, it scores a screenshot of the page.

Selected with ``--episode_end score_page`` (the file is loaded by ``--external_plugins score_page.py``).
The rollout calls it once per episode, in the episode's sandbox session and before that session
closes:

1. :func:`screenshot_score` is sent to the sandbox as source and run there: it opens index.html
   with Playwright, takes a screenshot and POSTs it to ``{TWINKLE_BASE_URL}/rewards/<name>``. The
   rollout hands those variables to every script it runs in the session; ``<name>`` is a reward
   model of ``--orm`` (``TWINKLE_REWARDS`` lists the ones ``--sandbox_rewards`` serves there).
2. The endpoint answers the script with the score and tallies nothing; the script prints it.
3. The plugin parses that printed float and returns ``{'scores': [score], 'evidence': ...}``; the
   rollout folds the vector into the episode's ``rewards.env`` (``--sandbox_reward_weights`` weighs
   the slots, ``--env_reward_weight`` the whole env reward). A failed run raises, and the rollout
   drops the episode's env reward with a warning.

Needs Playwright with Chromium where the sandbox runs: ``pip install playwright && playwright install chromium``.
"""
import inspect
from typing import Any

from swift.dev.episode_end import EpisodeEndPlugin
from swift.dev.utils.plugin import PluginRegistry

__all__ = ['screenshot_score', 'ScorePage']


def screenshot_score() -> float:
    """Runs INSIDE the sandbox; only this function's source travels, so it imports what it needs."""
    import base64
    import json
    import os
    import urllib.request
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={'width': 1024, 'height': 768})
        page.goto(f'file://{os.path.abspath("index.html")}')
        screenshot = base64.b64encode(page.screenshot()).decode()
        browser.close()
    request = urllib.request.Request(
        f"{os.environ['TWINKLE_BASE_URL']}/rewards/{os.environ['TWINKLE_REWARDS'].split()[0]}",
        data=json.dumps({
            'messages': [{
                'role': 'user',
                'content': 'How good is the web page in this screenshot?',
            }],
            'images': [f'data:image/png;base64,{screenshot}'],
        }).encode(),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f"Bearer {os.environ['TWINKLE_API_KEY']}"
        },
    )
    return json.loads(urllib.request.urlopen(request, timeout=120).read())['score']


@PluginRegistry.register('episode_end', 'score_page')
class ScorePage(EpisodeEndPlugin):

    def __init__(self, args: Any = None, **kwargs) -> None:
        super().__init__(args, **kwargs)
        self.source = inspect.getsource(screenshot_score) + '\nprint(screenshot_score())\n'

    def __call__(self, trajectory: Any, env: Any, episode_id: str) -> Any:
        code, output = env.run_script(episode_id, self.source, 'python')
        if code != 0:
            raise RuntimeError(f'screenshot scoring failed in the sandbox: {output[-300:]}')
        try:
            score = float(output.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise RuntimeError(f'screenshot scoring printed no score: {output[-300:]}') from exc
        return {'scores': [score], 'evidence': {'page_scored': True}}
