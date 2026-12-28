# Copyright (c) ModelScope Contributors. All rights reserved.
"""Episode-end plugin of coding_pro.sh: full-page screenshot + defect census + checks + optional RM score.

Differences from ../score_page.py, each fixing a measured gap of the basic example:
- full_page screenshot (the basic one crops at 768px, so below-fold layout never reaches the RM);
- wait_until='networkidle' + a settle delay (the basic one shoots mid-load);
- console errors, page errors and external requests are counted and returned, so the
  ``page_defects`` reward rule (page_rules.py) can penalise defects the checklist does not cover;
- the row's ``checks`` column (packed in user_data) is scored here with the verifier library
  (``run_checks``) inside the live env session, before it closes;
- the RM POST is optional: without TWINKLE_REWARDS (eval serves no RM) the score vector carries
  the check score alone; when an RM is served the vector is fixed-length two slots, and a page that
  failed to load carries 0.0 in the RM slot (the check score still grades the workspace).

Returns ``{'scores': [check_score, rm_score], 'evidence': {**census, 'check_report': ...}}`` (one slot
when no RM is served); the rollout folds the vector into rewards.env at --sandbox_reward_weights
(1.0 1.0 in coding_pro.sh). A crash or non-finite score raises, and the rollout drops the episode's
env reward with a warning.
"""
import inspect
from typing import Any

from swift.dev.episode_end import EpisodeEndPlugin
from swift.dev.utils.plugin import PluginRegistry

__all__ = ['page_census', 'ScorePagePro']


def page_census() -> dict:
    """Runs INSIDE the sandbox; only this function's source travels, so it imports what it needs."""
    import base64
    import json
    import os
    import urllib.request
    from playwright.sync_api import sync_playwright

    console_errors, page_errors, external = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={'width': 1280, 'height': 900})
        page.on('console', lambda m: console_errors.append(m.text) if m.type == 'error' else None)
        page.on('pageerror', lambda e: page_errors.append(str(e)))
        page.on('request', lambda r: external.append(r.url) if r.url.startswith(('http://', 'https://')) else None)
        load_ok = True
        try:
            page.goto(f'file://{os.path.abspath("index.html")}', wait_until='networkidle', timeout=30000)
            page.wait_for_timeout(500)
        except Exception:
            load_ok = False
        screenshot = base64.b64encode(page.screenshot(full_page=True)).decode() if load_ok else ''
        browser.close()
    census = {
        'page_scored': False,
        'load_ok': load_ok,
        'console_errors': len(console_errors),
        'page_errors': len(page_errors),
        'external_requests': len(external),
    }
    # Eval evidence mode (TWINKLE_EVAL_ARTIFACTS=1, set by the eval run): return the full-page
    # screenshot and page HTML so the eval harness can archive them per episode for base-vs-trained
    # comparison. Training does not set the flag, so its episode_end stays the small census (no bloat).
    if os.environ.get('TWINKLE_EVAL_ARTIFACTS'):
        census['screenshot'] = screenshot
        try:
            with open('index.html', encoding='utf-8') as html_file:
                census['html'] = html_file.read()
        except Exception:
            census['html'] = ''
    rewards = os.environ.get('TWINKLE_REWARDS', '')
    census['rm_requested'] = bool(rewards)
    if load_ok and rewards:
        try:
            request = urllib.request.Request(
                f"{os.environ['TWINKLE_BASE_URL']}/rewards/{rewards.split()[0]}",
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
            census['rm_score'] = json.loads(urllib.request.urlopen(request, timeout=120).read())['score']
            census['page_scored'] = True
        except Exception:
            # RM unavailable (e.g. its server replica was retired): pad the RM slot with 0.0 so the
            # score vector keeps its fixed length and the objective check reward still trains the
            # policy, instead of crashing page_census and dropping the whole env reward.
            census['rm_score'] = 0.0
            census['page_scored'] = False
    return census


@PluginRegistry.register('episode_end', 'score_page_pro')
class ScorePagePro(EpisodeEndPlugin):

    def __init__(self, args: Any = None, **kwargs) -> None:
        super().__init__(args, **kwargs)
        self.source = inspect.getsource(page_census) + '\nimport json; print(json.dumps(page_census()))\n'

    def __call__(self, trajectory: Any, env: Any, episode_id: str) -> Any:
        import json
        from twinkle.data_format import ground_truth, last_assistant_text
        from twinkle_agentic.verifier import CheckContext, checks_from_dicts, run_checks

        code, output = env.run_script(episode_id, self.source, 'python')
        if code != 0:
            raise RuntimeError(f'page census failed in the sandbox: {output[-300:]}')
        try:
            census = json.loads(output.strip().splitlines()[-1])
        except Exception as exc:
            raise RuntimeError(f'page census printed no JSON: {output[-300:]}') from exc
        # The checks ride user_data now; they run in the episode's live session, whose workspace
        # holds the page the agent left behind.
        checks = checks_from_dicts(ground_truth(trajectory, 'checks') or [])
        report = run_checks(
            checks,
            CheckContext(
                workspace=env.workspace(episode_id),
                final_answer=last_assistant_text(trajectory),
                env=env,
                episode_id=episode_id))
        # Fixed-length score vector: when an RM slot is served (rm_requested) the vector always carries
        # two slots to match --sandbox_reward_weights; a page that failed to load has no rm_score, so its
        # RM slot is 0.0 instead of shortening the vector and dropping the whole env reward on a mismatch.
        scores = [float(report.score)]
        if census.get('rm_requested'):
            scores.append(float(census.get('rm_score', 0.0)))
        return {'scores': scores, 'evidence': {**census, 'check_report': report.to_dict()}}
