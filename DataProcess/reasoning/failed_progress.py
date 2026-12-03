"""Repair only failed nodes from an existing canonical v5.5 output directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import generate as g


PROGRESS_PROMPT = """Identify the current instruction clause and what would visibly establish its completion. Compare the current frame with the relevant earlier frames. In progress, state the strongest observation that supports approaching, crossing, or reaching the target. Seeing a landmark alone does not establish arrival. If the view is ambiguous, describe the last supported position. In next_plan, continue from that position. Recommend stopping now only when the observed position satisfies the instruction's stopping condition."""
PROMPT_ID = 'failed-progress-' + g.digest(PROGRESS_PROMPT)[:12]


def read(path):
    return json.loads(path.read_bytes())


def repair_episode(path, output, settings, teacher, retries):
    record = read(path)
    if not record['failed_nodes']:
        return 0
    if record['teacher'] != settings or record['image_files'] != [g.file_identity(p) for p in record['images']]:
        raise ValueError(f'Original teacher or episode inputs differ: {path}')

    accepted = {n['step']: n for n in record['nodes']}
    failed = {n['step']: n for n in record['failed_nodes']}
    supplied = {n['step']: n for n in record['supplied_nodes']}
    groups = [*accepted, *failed, *(n['step'] for n in record['excluded_nodes'])]
    if (set(groups) != set(supplied) or len(groups) != len(set(groups))
            or len(supplied) != len(record['supplied_nodes']) or len(accepted) != len(record['nodes'])
            or len(failed) != len(record['failed_nodes'])):
        raise ValueError(f'Inconsistent step IDs: {path}')
    profile = dict(settings, repair_prompt=PROMPT_ID)
    actions = record['actions']
    recovered = 0
    for step in sorted(failed):
        prior = max((s for s in accepted if s < step), default=None)
        previous = g.canonical_reason_text(accepted[prior]['reasoning']) if prior is not None else None
        history = g.memory_steps(step, settings['history_frames'], prior)
        instruction = record['instruction']
        prompt = g.canonical_node_prompt(instruction, supplied[step], actions, history, previous, prior)
        current = g.image_turn(prompt + '\n\n' + PROGRESS_PROMPT, record['images'], history, 'causal history/current')
        messages = [dict(role='system', content=g.SYSTEM), current]
        remaining = actions.index('stop', step) - step if 'stop' in actions[step:] else None

        def validate(value):
            return g.validate_canonical_reason(value, history, instruction, remaining, previous)

        try:
            value, request_id = g.request_json(teacher, messages, validate, profile, output, retries)
        except (ValueError, KeyError, TypeError) as exc:
            failed[step] = dict(failed[step], repair_prompt=PROMPT_ID, last_repair_error=str(exc))
        else:
            accepted[step] = dict(**supplied[step], reasoning=value, history_steps=history, correction_steps=[],
                                  previous_reasoning=previous, previous_reasoning_step=prior,
                                  previous_progress_state=None, request_id=request_id,
                                  review_status='pending', repair_prompt=PROMPT_ID)
            del failed[step]
            recovered += 1
        record['nodes'] = [accepted[s] for s in sorted(accepted)]
        record['failed_nodes'] = list(failed.values())
        record['generation_status'] = 'partial' if failed else 'complete'
        record['segments'] = g.make_segments(record['nodes'], len(record['images']), reason_fn=g.canonical_reason_text)
        g.atomic(path, record)
    return recovered


def run(output, workers, retries):
    manifest = read(output / 'manifest.json')
    settings = manifest['settings']
    if (not settings.get('canonical_v5') or settings.get('schema_version') != g.CANONICAL_VERSION
            or settings.get('backend') != 'vllm'):
        raise ValueError('Expected an existing canonical v5.5 vLLM run')
    for package, expected in settings['library_versions'].items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed != expected:
            raise ValueError(f'{package} differs from original run: {installed} vs {expected}')
    sources = ('core.py', 'teacher.py', 'generate.py', 'expert_progress.py', 'canonical_v5.py', 'response_reuse.py')
    if settings['code_hash'] != g.digest({name: (g.HERE / name).read_text() for name in sources}):
        raise ValueError('Original v5.5 generator differs from the run manifest')
    for item in settings['model_files'] + settings['weight_files']:
        if item != g.file_identity(item['path']):
            raise ValueError(f"Model input changed: {item['path']}")

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    audit = output / 'failed_progress_repairs' / stamp
    backup = audit / 'before'
    (backup / 'episodes').mkdir(parents=True)
    paths = sorted((output / 'episodes').glob('*.json'))
    if not paths:
        raise ValueError('No existing episode records to repair')
    targets = []
    initial_failed = 0
    for path in paths:
        record = read(path)
        if record['dataset'] != manifest['dataset'] or record['schema_version'] != g.CANONICAL_VERSION:
            raise ValueError(f'Dataset or schema differs from original run: {path}')
        if record['failed_nodes']:
            targets.append(path)
            initial_failed += len(record['failed_nodes'])
            shutil.copy2(path, backup / 'episodes' / path.name)
    for name in ('cot_new.json', 'cot_index.json', 'run_summary.json'):
        if (output / name).exists():
            shutil.copy2(output / name, backup / name)
    print(f'{audit.name}: {len(targets)} partial episodes, {initial_failed} failed nodes', flush=True)

    def repair(path):
        teacher = g.VLLMTeacher(SimpleNamespace(**settings, timeout=300))
        count = repair_episode(path, output, settings, teacher, retries)
        print(f"{path.stem} recovered={count}", flush=True)
        return count

    with ThreadPoolExecutor(max_workers=workers) as pool:
        recovered = sum(pool.map(repair, targets))

    summary_file = output / 'run_summary.json'
    summary = read(summary_file) if summary_file.exists() else {}
    rows = {entry['key']: entry for entry in summary.get('results', [])}
    failed = accepted = excluded = partial = 0
    for path in paths:
        record = read(path)
        nr, nf, ne = len(record['nodes']), len(record['failed_nodes']), len(record['excluded_nodes'])
        if nr + nf + ne != len(record['supplied_nodes']):
            raise ValueError(f'Inconsistent node coverage: {path}')
        if record['key'] in rows:
            rows[record['key']].update(nodes=nr, failed_nodes=nf)
        failed += nf
        accepted += nr
        excluded += ne
        partial += bool(nf)

    if initial_failed - failed != recovered:
        raise ValueError('Recovery totals do not match episode records')
    exported = g.export_cot(output)
    if exported != len(paths) - partial:
        raise ValueError('Export count differs from complete episode count')
    report = dict(prompt_id=PROMPT_ID, prompt=PROGRESS_PROMPT, finished_at=datetime.now(timezone.utc).isoformat(),
                  attempted_nodes=initial_failed, recovered_nodes=recovered, remaining_nodes=failed,
                  partial_episodes=partial, exported_episodes=exported)
    g.atomic(audit / 'report.json', report)
    if summary:
        summary.update(failed_nodes=failed, last_failed_progress_repair=report)
        summary['node_coverage'].update(eligible_in_written_records=accepted+failed, accepted=accepted,
                                        excluded=excluded, failed=failed)
        g.atomic(summary_file, summary)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failed-progress-prompt', action='store_true', required=True)
    parser.add_argument('--output-dir', required=True, type=Path, help='Existing generation/<dataset> directory')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--retries', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0:
        parser.error('workers must be positive and retries nonnegative')
    with (args.output_dir / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remaining = run(args.output_dir.resolve(), args.workers, args.retries)
    if remaining:
        raise SystemExit(1)
