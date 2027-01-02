# Copyright (c) ModelScope Contributors. All rights reserved.


def prepare_gs1_model(args, model):
    if args.model_type == 'gs1':
        model.calibrator.requires_grad_(False)
    return model
