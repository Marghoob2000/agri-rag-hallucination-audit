import numpy as np

class VerifierEvaluator:
    @staticmethod
    def compute_ece(confidences, accuracies, n_bins=5):
        confidences, accuracies = np.array(confidences), np.array(accuracies)
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i+1])
            if mask.sum() == 0: continue
            ece += (mask.sum() / len(confidences)) * abs(accuracies[mask].mean() - confidences[mask].mean())
        return float(ece)

    @staticmethod
    def compute_brier_score(confidences, accuracies):
        return float(np.mean((np.array(confidences) - np.array(accuracies)) ** 2))

    @staticmethod
    def compute_tie_rates(scores_continuous):
        scores_continuous = np.array(scores_continuous)
        scores_discrete = np.round(scores_continuous * 4 + 1)
        n = len(scores_continuous)
        if n < 2: return 0.0, 0.0
        c_ties, d_ties, total = 0, 0, n * (n - 1) / 2
        for i in range(n):
            for j in range(i + 1, n):
                if np.isclose(scores_continuous[i], scores_continuous[j], atol=1e-5): c_ties += 1
                if int(scores_discrete[i]) == int(scores_discrete[j]): d_ties += 1
        return float(c_ties / total), float(d_ties / total)

    @staticmethod
    def compute_pairwise_accuracy(correct_scores, incorrect_scores):
        c, inc = np.array(correct_scores), np.array(incorrect_scores)
        if len(c) == 0 or len(inc) == 0: return 0.0
        return float((np.sum(c > inc) + 0.5 * np.sum(c == inc)) / len(c))
