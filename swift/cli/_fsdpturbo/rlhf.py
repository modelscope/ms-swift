# Copyright (c) ModelScope Contributors. All rights reserved.
import sys

if __name__ == '__main__':
    from swift.cli._fsdpturbo.sft import ensure_npu_model_patch_disabled
    ensure_npu_model_patch_disabled(sys.argv)

    from swift.fsdpturbo.rlhf import fsdpturbo_rlhf_main
    fsdpturbo_rlhf_main()
