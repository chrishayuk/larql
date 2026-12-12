"""What the local-gate parity check reports, and what it lets through."""
import unittest

import check_ci_parity as parity

FMT = "cargo fmt -p larql-x -- --check\n"
LINT = "cargo clippy -p larql-x --all-targets -- -D warnings\n"
TEST = "cargo test -p larql-x\n"
POLICY = "python3 scripts/check_coverage_policy.py out.json crates/larql-x/coverage-policy.json\n"


def targets(**commands):
    return lambda name: commands[name.replace("-", "_")]


class MissingGates(unittest.TestCase):
    def test_a_local_gate_that_runs_everything_is_missing_nothing(self):
        expand = targets(larql_x_ci=FMT + LINT + TEST + POLICY)
        self.assertEqual(parity.missing_gates("larql-x", FMT + LINT + TEST + POLICY, expand), set())

    def test_coverage_behind_a_make_target_in_the_workflow_is_found(self):
        workflow = "        run: " + TEST + "        run: make larql-x-coverage-summary\n"
        expand = targets(larql_x_ci=TEST, larql_x_coverage_summary=POLICY)
        self.assertEqual(parity.missing_gates("larql-x", workflow, expand), {"coverage policy"})

    def test_a_lint_that_allows_warnings_is_not_the_lint_ci_runs(self):
        expand = targets(larql_x_ci="cargo clippy -p larql-x --all-targets\n")
        self.assertEqual(parity.missing_gates("larql-x", LINT, expand), {"lint"})

    def test_another_crates_commands_do_not_count(self):
        expand = targets(larql_x_ci=TEST.replace("larql-x", "larql-x-metal"))
        self.assertEqual(parity.missing_gates("larql-x", TEST, expand), {"test"})

    def test_a_local_gate_may_run_more_than_ci(self):
        expand = targets(larql_x_ci=FMT + TEST)
        self.assertEqual(parity.missing_gates("larql-x", TEST, expand), set())


if __name__ == "__main__":
    unittest.main()
