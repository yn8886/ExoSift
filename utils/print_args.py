def print_args(args):
    for title, names in (
        ('Basic Config', ('task_name', 'is_training', 'model_id', 'model')),
        ('Data Loader', ('data', 'root_path', 'data_path', 'features', 'target', 'freq', 'checkpoints')),
        ('Forecasting Task', ('seq_len', 'label_len', 'pred_len', 'inverse')),
        ('Model Parameters', ('enc_in', 'c_out', 'd_model', 'n_heads', 'e_layers', 'd_ff',
                              'dropout', 'embed', 'activation', 'patch_len', 'relation_weight', 'route_margin')),
        ('Run Parameters', ('num_workers', 'itr', 'train_epochs', 'batch_size', 'patience',
                            'training_seed', 'learning_rate', 'loss', 'val_loss', 'lradj', 'use_amp')),
        ('GPU', ('use_gpu', 'gpu', 'gpu_type', 'use_multi_gpu', 'devices')),
    ):
        print('\033[1m' + title + '\033[0m')
        for name in names:
            print(f'  {name:<22}{getattr(args, name)}')
        print()
