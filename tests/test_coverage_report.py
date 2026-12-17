"""Coverage thresholds preserve reading and occurrence denominators."""
import pytest

from phonetics.research.coverage import coverage_tables, publish_coverage


def test_inclusive_thresholds_and_joint_condition():
    counts = {'a': 1, 'b': 10, 'c': 11, 'd': 20}
    characters = {'a': {'A'}, 'b': {'B', 'C'}, 'c': {'D', 'E', 'F'},
                  'd': {'G', 'H'}}
    curves, summary = coverage_tables(counts, characters)
    frequency = {r['minimum']: r for r in curves if r['measure'] == 'occurrences'}
    assert frequency[1]['syllable_percent'] == 100
    assert frequency[1]['occurrence_percent'] == 100
    assert frequency[11]['syllables'] == 2
    assert frequency[11]['occurrences'] == 31
    assert summary[-1]['syllables'] == 1
    assert summary[-1]['occurrences'] == 11
    for measure in ('characters', 'occurrences'):
        rows = [r for r in curves if r['measure'] == measure]
        for left, right in zip(rows, rows[1:]):
            assert left['syllables'] >= right['syllables']
            assert left['occurrences'] >= right['occurrences']


def test_empty_population_is_rejected():
    with pytest.raises(ValueError, match='nonempty'):
        coverage_tables({}, {})


def test_report_rejects_wrong_manifest_pin_without_output(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    (source / 'manifest.json').write_text('{}', encoding='utf-8')
    target = tmp_path / 'report'
    with pytest.raises(ValueError, match='pin mismatch'):
        publish_coverage(source, '0' * 64, target)
    assert not target.exists()


def test_report_rejects_output_inside_input(tmp_path):
    with pytest.raises(ValueError, match='separate'):
        publish_coverage(tmp_path, '0' * 64, tmp_path / 'report')
