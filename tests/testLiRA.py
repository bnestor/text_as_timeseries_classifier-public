"""
testLiRA.py

run a unittest for LiRA
"""

import unittest
import torch
import numpy as np
import tempfile
import pathlib
from src.LiRA import (
    create_shadow_membership_with_canaries,
    evaluate_attack,
)
from src.attack_util import (
    hinge_score,
    logit_score,
    logit_score_from_probs,
    lira_attack_loo,
)


class TestCanaries(unittest.TestCase):
    """Test canary creation functionality"""

    def test_create_canaries_size(self):
        """Test that correct number of canaries are created"""
        dataset_size = 1000
        num_canaries = 100
        num_shadow_models = 12
        # canary_mask = create_canaries(dataset_size, num_canaries, seed=42)
        shadow_membership_mask, canary_mask = create_shadow_membership_with_canaries(
            dataset_size, num_shadow_models, num_canaries, seed=42
        )

        self.assertEqual(canary_mask.sum().item(), num_canaries)
        self.assertEqual(len(canary_mask), dataset_size)
        self.assertEqual(canary_mask.dtype, torch.bool)


class TestShadowMembership(unittest.TestCase):
    """Test shadow model membership mask creation"""

    def test_shadow_membership_shape(self):
        """Test that membership masks have correct shape"""
        dataset_size = 1000
        num_canaries = 100
        num_shadow_models = 64
        shadow_membership_mask, canary_mask = create_shadow_membership_with_canaries(
            dataset_size, num_shadow_models, num_canaries, seed=42
        )

        self.assertEqual(
            shadow_membership_mask.shape, (dataset_size, num_shadow_models)
        )
        self.assertEqual(shadow_membership_mask.dtype, torch.bool)

    def test_shadow_membership_split(self):
        """Test that each shadow model sees 50% of data"""
        dataset_size = 1000
        num_canaries = 100
        num_shadow_models = 64
        shadow_membership_mask, canary_mask = create_shadow_membership_with_canaries(
            dataset_size, num_shadow_models, num_canaries, seed=42
        )

        for i in range(num_shadow_models):
            in_count = shadow_membership_mask[:, i].sum().item()
            # Each shadow model should have exactly 50% of data
            self.assertEqual(in_count, dataset_size // 2)


class TestScoreFunctions(unittest.TestCase):
    """Test score computation functions (hinge and logit)"""

    def setUp(self):
        """Set up test data"""
        self.num_samples = 10
        self.num_classes = 5
        # Create simple logits: (num_samples, num_classes)
        torch.manual_seed(42)
        self.logits = torch.randn(
            self.num_samples, self.num_classes, dtype=torch.float64
        )
        # Create labels (each sample has a different class)
        self.labels = torch.arange(self.num_samples) % self.num_classes

    def test_hinge_score_values(self):
        """Test that hinge score is target_logit - max_non_target_logit"""
        scores = hinge_score(self.logits, self.labels)

        for i in range(self.num_samples):
            target_logit = self.logits[i, self.labels[i]]
            non_target_logits = torch.cat(
                [self.logits[i, : self.labels[i]], self.logits[i, self.labels[i] + 1 :]]
            )
            expected_score = target_logit - non_target_logits.max()
            self.assertAlmostEqual(scores[i].item(), expected_score.item(), places=10)

    def test_logit_score_relationship_to_probs(self):
        """Test logit score computation via probabilities"""
        # Compute via logits directly
        scores_direct = logit_score(self.logits, self.labels)

        # Compute via probabilities
        probs = torch.softmax(self.logits, dim=-1)
        scores_from_probs = logit_score_from_probs(probs, self.labels)

        # Should be approximately equal
        torch.testing.assert_close(
            scores_direct, scores_from_probs, rtol=1e-5, atol=1e-8
        )

    def test_score_multidimensional(self):
        """Test scores work with additional dimensions (shadow models, augmentations)"""
        # Shape: (num_samples, num_shadow, num_aug, num_classes)
        multi_logits = torch.randn(5, 3, 2, 4, dtype=torch.float64)
        labels = torch.tensor([0, 1, 2, 3, 0])

        hinge_scores = hinge_score(multi_logits, labels)
        logit_scores = logit_score(multi_logits, labels)

        self.assertEqual(hinge_scores.shape, (5, 3, 2))
        self.assertEqual(logit_scores.shape, (5, 3, 2))


class TestLiRAAttack(unittest.TestCase):
    """Test LiRA attack implementation"""

    def setUp(self):
        """Set up test data for LiRA attack"""
        torch.manual_seed(42)
        np.random.seed(42)

        self.num_samples = 50
        self.num_shadow = 10
        self.num_aug = 1

        # Create shadow scores: (num_samples, num_shadow, num_aug)
        self.shadow_scores = torch.randn(
            self.num_samples, self.num_shadow, self.num_aug, dtype=torch.float64
        )

        # Create membership mask
        self.shadow_membership = torch.zeros(
            self.num_samples, self.num_shadow, dtype=torch.bool
        )
        for i in range(self.num_shadow):
            # Each shadow model sees random 50% of data
            perm = torch.randperm(self.num_samples)
            self.shadow_membership[perm[: self.num_samples // 2], i] = True

        # Create target scores (same shape as one shadow model's scores)
        self.target_scores = torch.randn(
            self.num_samples, self.num_aug, dtype=torch.float64
        )

    def test_lira_attack_loo_membership_count(self):
        """Test that LOO attack has balanced membership"""
        attack_scores, attack_membership = lira_attack_loo(
            self.shadow_scores, self.shadow_membership
        )

        # Total members should be sum of all shadow memberships
        total_members = attack_membership.sum().item()
        expected_members = self.shadow_membership.sum().item()
        self.assertEqual(total_members, expected_members)

    def test_lira_attack_sign(self):
        """Test that LiRA scores are positive for members, negative for non-members (on average)"""
        # Create synthetic data where members have higher scores
        shadow_scores = torch.zeros(20, 10, 1, dtype=torch.float64)
        membership = torch.zeros(20, 10, dtype=torch.bool)

        for i in range(10):
            # Each shadow model sees first 10 samples
            membership[:10, i] = True
            # Members get higher scores
            shadow_scores[:10, i, 0] = torch.randn(10) + 2.0  # Mean 2.0
            shadow_scores[10:, i, 0] = torch.randn(10) - 2.0  # Mean -2.0

        attack_scores, attack_membership = lira_attack_loo(shadow_scores, membership)

        # On average, member scores should be higher
        member_scores = attack_scores[attack_membership]
        non_member_scores = attack_scores[~attack_membership]
        self.assertGreater(member_scores.mean().item(), non_member_scores.mean().item())


class TestEvaluateAttack(unittest.TestCase):
    """Test attack evaluation metrics"""

    def setUp(self):
        """Set up synthetic attack data"""
        torch.manual_seed(42)
        # Create 100 members and 100 non-members
        # Members get higher scores
        member_scores = torch.randn(100) + 1.0  # Mean 1.0
        non_member_scores = torch.randn(100) - 1.0  # Mean -1.0

        self.attack_scores = torch.cat([member_scores, non_member_scores])
        self.attack_membership = torch.cat(
            [torch.ones(100, dtype=torch.bool), torch.zeros(100, dtype=torch.bool)]
        )

        # Shuffle to mix members and non-members
        perm = torch.randperm(200)
        self.attack_scores = self.attack_scores[perm]
        self.attack_membership = self.attack_membership[perm]

    def test_evaluate_attack_metrics(self):
        """Test that evaluation returns expected metrics"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = pathlib.Path(tmpdir)

            metrics = evaluate_attack(
                self.attack_scores, self.attack_membership, output_dir, suffix="test"
            )

            # Check that all expected metrics are present
            self.assertIn("tpr_at_fpr_0.001", metrics)
            self.assertIn("tpr_at_fpr_0.01", metrics)
            self.assertIn("accuracy", metrics)
            self.assertIn("auc", metrics)

            # Check that metrics are in valid ranges
            for key, value in metrics.items():
                if key.startswith("tpr") or key in ["accuracy", "auc"]:
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)

    def test_evaluate_attack_perfect_separation(self):
        """Test metrics with perfectly separated scores"""
        # Perfect separation: all members score 1, all non-members score 0
        perfect_scores = torch.cat([torch.ones(100), torch.zeros(100)])
        perfect_membership = torch.cat(
            [torch.ones(100, dtype=torch.bool), torch.zeros(100, dtype=torch.bool)]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = pathlib.Path(tmpdir)

            metrics = evaluate_attack(
                perfect_scores, perfect_membership, output_dir, suffix="perfect"
            )

            # With perfect separation, AUC should be 1.0
            self.assertAlmostEqual(metrics["auc"], 1.0, places=2)

            # TPR at all FPR levels should be 1.0
            for key in metrics:
                if key.startswith("tpr_at_fpr"):
                    self.assertAlmostEqual(metrics[key], 1.0, places=2)

    def test_evaluate_attack_random_guessing(self):
        """Test metrics with random (non-informative) scores"""
        # Random scores: no signal
        random_scores = torch.randn(200)
        random_membership = torch.cat(
            [torch.ones(100, dtype=torch.bool), torch.zeros(100, dtype=torch.bool)]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = pathlib.Path(tmpdir)

            metrics = evaluate_attack(
                random_scores, random_membership, output_dir, suffix="random"
            )

            # With random guessing, AUC should be close to 0.5
            self.assertAlmostEqual(metrics["auc"], 0.5, delta=0.1)

    def test_evaluate_attack_saves_files(self):
        """Test that evaluation saves scores and membership to files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = pathlib.Path(tmpdir)

            evaluate_attack(
                self.attack_scores, self.attack_membership, output_dir, suffix="test"
            )

            # Check that files are created
            self.assertTrue((output_dir / "attack_scores_test.pt").exists())
            self.assertTrue((output_dir / "attack_membership_test.pt").exists())

            # Check that saved data matches input
            saved_scores = torch.load(output_dir / "attack_scores_test.pt")
            saved_membership = torch.load(output_dir / "attack_membership_test.pt")

            torch.testing.assert_close(saved_scores, self.attack_scores)
            torch.testing.assert_close(saved_membership, self.attack_membership)


class TestSampleLevelVsPopulationLevel(unittest.TestCase):
    """Test the difference between sample-level and population-level privacy"""

    def test_vulnerable_samples_vs_population(self):
        """
        Test that a small number of highly vulnerable samples can exist
        even when population-level metrics look good.

        This demonstrates the key insight from the paper.
        """
        num_samples = 1000
        num_shadow = 20

        # Create scores where most samples have no signal,
        # but a few are highly vulnerable
        shadow_scores = torch.zeros(num_samples, num_shadow, 1, dtype=torch.float64)
        membership = torch.zeros(num_samples, num_shadow, dtype=torch.bool)

        # Most samples: random scores (no vulnerability)
        for i in range(num_shadow):
            membership[: num_samples // 2, i] = True
            shadow_scores[:, i, 0] = torch.randn(num_samples) * 0.1

        # But top 10 samples are HIGHLY vulnerable
        for i in range(num_shadow):
            # When these samples are members, they get very high scores
            vulnerable_members = membership[:10, i]
            shadow_scores[:10, i, 0][vulnerable_members] = 10.0
            shadow_scores[:10, i, 0][~vulnerable_members] = -10.0

        attack_scores, attack_membership = lira_attack_loo(shadow_scores, membership)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = pathlib.Path(tmpdir)

            # Population-level evaluation
            metrics = evaluate_attack(
                attack_scores, attack_membership, output_dir, suffix="population"
            )

            # Population-level TPR should be relatively low
            # (only 10 out of num_samples*num_shadow/2 members are vulnerable)
            population_tpr = metrics["tpr_at_fpr_0.01"]

            # But if we look at just the vulnerable samples (first 10)
            vulnerable_mask = torch.zeros(num_samples * num_shadow, dtype=torch.bool)
            for i in range(num_shadow):
                vulnerable_mask[i * num_samples : (i * num_shadow) + 10] = True

            vulnerable_scores = attack_scores[vulnerable_mask]
            vulnerable_membership = attack_membership[vulnerable_mask]

            # Sample-level evaluation for vulnerable samples
            vulnerable_metrics = evaluate_attack(
                vulnerable_scores,
                vulnerable_membership,
                output_dir,
                suffix="vulnerable",
            )

            sample_level_tpr = vulnerable_metrics["tpr_at_fpr_0.01"]

            # Sample-level TPR for vulnerable samples should be MUCH higher
            # than population-level TPR
            self.assertGreater(sample_level_tpr, population_tpr)

            # In fact, vulnerable samples should have high TPR
            self.assertGreater(sample_level_tpr, 0.5)


if __name__ == "__main__":
    unittest.main()
