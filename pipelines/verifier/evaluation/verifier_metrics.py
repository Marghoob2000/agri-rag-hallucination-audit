import numpy as np

class VerifierEvaluator:
    @staticmethod
    def compute_ece(confidences, accuracies, n_bins=5):
        confidences = np.array(confidences)
        accuracies = np.array(accuracies)
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i+1])
            if mask.sum() == 0:
                continue
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / len(confidences)) * abs(bin_acc - bin_conf)
        return float(ece)

    @staticmethod
    def compute_brier_score(confidences, accuracies):
        confidences = np.array(confidences)
        accuracies = np.array(accuracies)
        return float(np.mean((confidences - accuracies) ** 2))

    @staticmethod
    def compute_tie_rates(scores_continuous, max_discrete_score=5):
        scores_continuous = np.array(scores_continuous)
        scores_discrete = np.round(scores_continuous * (max_discrete_score - 1) + 1)
        n = len(scores_continuous)
        if n < 2:
            return 0.0, 0.0
        continuous_ties = 0
        discrete_ties = 0
        total_pairs = n * (n - 1) / 2
        for i in range(n):
            for j in range(i + 1, n):
                if np.isclose(scores_continuous[i], scores_continuous[j], atol=1e-5):
                    continuous_ties += 1
                if int(scores_discrete[i]) == int(scores_discrete[j]):
                    discrete_ties += 1
        return float(continuous_ties / total_pairs), float(discrete_ties / total_pairs)

    @staticmethod
    def compute_pairwise_accuracy(correct_scores, incorrect_scores):
        correct_scores = np.array(correct_scores)
        incorrect_scores = np.array(incorrect_scores)
        if len(correct_scores) == 0 or len(incorrect_scores) == 0:
            return 0.0
        wins = np.sum(correct_scores > incorrect_scores)
        ties = np.sum(correct_scores == incorrect_scores)
        return float((wins + 0.5 * ties) / len(correct_scores))
