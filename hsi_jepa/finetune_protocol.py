"""Explicit predictor/head fine-tuning modes shared by the two spatial models."""


def add_protocol_arguments(parser):
    parser.add_argument("--ft_mode", choices=["joint", "staged"], default=None,
                        help="joint: predictor+head from epoch 1; staged: head first, then predictor+head (default)")
    parser.add_argument("--stage1_epochs", type=int, default=None,
                        help="Head-first epochs for staged mode (default 30); legacy value 0 selects joint mode")


def resolve_protocol(parser, args):
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.stage1_epochs is not None and args.stage1_epochs < 0:
        parser.error("--stage1_epochs must be nonnegative")
    if args.ft_mode is None:
        args.ft_mode = "joint" if args.stage1_epochs == 0 else "staged"
    if args.ft_mode == "joint":
        if args.stage1_epochs not in (None, 0):
            parser.error("--ft_mode joint requires --stage1_epochs 0 or omission")
        args.stage1_epochs = 0
    else:
        if args.stage1_epochs is None:
            args.stage1_epochs = 30
        if not 0 < args.stage1_epochs < args.epochs:
            parser.error("staged mode requires 0 < --stage1_epochs < --epochs so both stages run")
    return args


def protocol_directory(args):
    return "joint" if args.ft_mode == "joint" else f"staged_s{args.stage1_epochs}"
