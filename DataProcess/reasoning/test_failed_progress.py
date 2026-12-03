"""Regression tests for opt-in repair of failed canonical progress annotations."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as g
import annotate
from failed_progress import PROMPT_ID, PROGRESS_PROMPT, repair_episode


class FailedProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        instruction = 'Walk along the hallway and stop beside the doorway.'
        images = []
        for step in range(8):
            path = self.output / f'frame-{step}.jpg'
            path.write_bytes(f'Synthetic observation {step}'.encode())
            images.append(str(path))
        self.settings = dict(canonical_v5=True, schema_version=g.CANONICAL_VERSION,
                             history_frames=8, thinking=False, decoding='greedy')
        self.response = dict(scene='The hallway opens beside a wooden doorway.',
                             evidence_steps=[3], progress='The doorway is now visible ahead.',
                             instruction_span='Walk along the hallway',
                             next_plan='Approach the doorway along the hallway.')
        supplied = [dict(step=i, type='newroom') for i in (1, 3, 5)]
        self.successful = []
        for i in (1, 5):
            reasoning = dict(self.response, evidence_steps=[i], progress=f'An existing observation at position {i}.')
            self.successful.append(dict(step=i, type='newroom', reasoning=reasoning,
                                        request_id=f'original-{i}', previous_reasoning_step=1 if i==5 else None))
        key = json.dumps(['dagger_r2r', '21', 0], separators=(',', ':'))
        self.path = self.output / 'episodes' / f'{g.digest(key)}.json'
        record = dict(dataset='dagger_r2r', episode_id='21', instruction_index=0, key=key,
                      schema_version=g.CANONICAL_VERSION, instruction=instruction, actions=['forward'] * 7 + ['stop'],
                      teacher=self.settings, generation_status='partial', review_status='pending',
                      nodes=self.successful, supplied_nodes=supplied, excluded_nodes=[],
                      failed_nodes=[dict(step=3, error='Stopping conflict')],
                      images=images, image_files=[g.file_identity(p) for p in images],
                      segments=g.make_segments(self.successful, len(images), reason_fn=g.canonical_reason_text))
        g.atomic(self.path, record)

    def repair(self, response):
        teacher = Mock()
        teacher.generate.return_value = dict(text=json.dumps(response))
        recovered = repair_episode(self.path, self.output, self.settings, teacher, 0)
        return teacher, recovered, json.loads(self.path.read_text())

    def test_repairs_only_missing_step_with_causal_images_and_preserves_other_nodes(self):
        teacher, recovered, record = self.repair(self.response)
        self.assertEqual(recovered, 1)
        teacher.generate.assert_called_once()
        self.assertEqual(record['generation_status'], 'complete')
        self.assertEqual(record['failed_nodes'], [])
        before, repaired, after = record['nodes']
        self.assertEqual([before, after], self.successful)
        self.assertEqual(repaired['step'], 3)
        self.assertEqual(repaired['reasoning'], self.response)
        self.assertEqual(repaired['repair_prompt'], PROMPT_ID)
        request = json.loads((self.output / 'requests' / f"{repaired['request_id']}.json").read_text())
        self.assertEqual(request['parsed'], self.response)
        self.assertEqual(request['settings']['repair_prompt'], PROMPT_ID)
        self.assertEqual(request['image_files'], record['image_files'][:4])
        self.assertIn(PROGRESS_PROMPT, teacher.generate.call_args.args[0][-1]['content'][0]['text'])
        self.assertEqual(record['segments'], g.make_segments(record['nodes'], 8, reason_fn=g.canonical_reason_text))
        self.assertEqual(g.export_cot(self.output), 1)
        original = self.path.read_bytes()
        teacher, recovered, _ = self.repair({})
        teacher.generate.assert_not_called()
        self.assertEqual(recovered, 0)
        self.assertEqual(self.path.read_bytes(), original)

    def test_validation_failure_keeps_only_previously_successful_nodes(self):
        _, recovered, record = self.repair(dict(self.response, evidence_steps=[7]))
        self.assertEqual(recovered, 0)
        self.assertEqual(record['generation_status'], 'partial')
        self.assertEqual([entry['step'] for entry in record['failed_nodes']], [3])
        self.assertEqual(record['nodes'], self.successful)
        self.assertEqual(g.export_cot(self.output), 0)

    def test_launcher_uses_original_generator_unless_explicitly_enabled(self):
        with patch('generate.main') as normal, patch('failed_progress.main') as repair:
            with patch.object(sys, 'argv', ['annotate.py', '--canonical-v5']):
                annotate.main()
            normal.assert_called_once_with()
            repair.assert_not_called()
            with patch.object(sys, 'argv', ['annotate.py', '--failed-progress-prompt', '--output-dir', str(self.output)]):
                annotate.main()
            normal.assert_called_once_with()
            repair.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
