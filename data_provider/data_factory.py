from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from torch import Generator
from torch.utils.data import DataLoader


data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    data_set = Data(
        args=args,
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
    )
    print(flag, len(data_set))
    generator = None
    if hasattr(args, 'training_seed'):
        split_seed = {'train': 1, 'val': 2, 'test': 3}[flag.lower()]
        generator = Generator().manual_seed(args.training_seed + split_seed)
    data_loader = DataLoader(
        data_set,
        batch_size=args.batch_size,
        shuffle=flag not in ('test', 'TEST'),
        num_workers=args.num_workers,
        drop_last=False,
        generator=generator,
    )
    return data_set, data_loader
