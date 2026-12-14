/* SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0 */
#include <hyperl.h>
#include <stdio.h>
#include "margin.h"

int main(int argc, char **argv) {
    const float scores[] = {-3, 2, 5, 1};
    const struct hl_vector input = {scores, 4};
    const struct hl_step relu = {HL_RELU, 0, 0};
    size_t count = 0;
    float out[4];
    if (hl_execute(&input, 1, &relu, 1, 1, out, 4, &count, NULL, NULL) != HL_OK || count != 4)
        return 1;
    goose_init(argc, argv);
    float margin = score_margin((sl_f32){out, (int64_t)count});
    float tied[] = {5, 5};
    int ok = margin == 3 && score_margin((sl_f32){tied, 2}) == 0 &&
             score_margin((sl_f32){out, 1}) == 0;
    goose_exit();
    printf("HyperL scores: %g %g %g %g; Goose margin: %g\n", out[0], out[1], out[2], out[3], margin);
    return ok ? 0 : 1;
}
