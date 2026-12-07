// SPDX-License-Identifier: Apache-2.0
#pragma once

// Ordinary compact tables need rebasing only when resident suffix token IDs
// overlap the scratch pages. The scheduler packs (shift, cutoff) into the
// existing row boundary. Nonnegative boundaries retain their original ABI.
__aicore__ inline int32_t SfaHistoryEnd(int32_t boundary)
{
    return boundary < 0 ? (~boundary & 32767) : boundary;
}

__aicore__ inline int32_t SfaLiveShift(int32_t boundary)
{
    return boundary < 0 ? (~boundary >> 15) : 0;
}
