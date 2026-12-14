// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
// Scores come from a completed HyperL graph. Ties have margin zero.
export fn score_margin(scores: const f32[:]) -> f32 {
    if scores.len < 2 { return 0.0; }
    var best = scores[0];
    var second = scores[1];
    if second > best {
        let swap = best;
        best = second;
        second = swap;
    }
    for i in 2..scores.len {
        let score = scores[i];
        if score >= best {
            second = best;
            best = score;
        } else if score > second {
            second = score;
        }
    }
    return best - second;
}
