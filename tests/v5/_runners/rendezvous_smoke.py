# Copyright (c) ModelScope Contributors. All rights reserved.
"""Two-rank rendezvous smoke, run by path from test_s0_infra.py (never imported).

Both ranks must all-reduce rank+1 to 3 via --rdzv-backend=c10d --rdzv-endpoint=localhost:0;
the --master_port=0 form hangs because rank 1 dials port 0.
"""
import torch
import torch.distributed as dist


def main() -> None:
    dist.init_process_group(backend='gloo')
    try:
        rank = dist.get_rank()
        value = torch.tensor([rank + 1], dtype=torch.float64)
        dist.all_reduce(value)
        assert int(value.item()) == 3, f'rank {rank} saw {value.item()}, expected the 1+2 all-reduce'
        print(f'rank{rank} rendezvous-ok', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
