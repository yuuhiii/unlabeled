# unlabeled

Diamond 3 1v1 StrikerNet bot on top of `rlch` (rocketsim_cuda). Overlay repo:
paths mirror an `rlch` checkout, so copy this tree over one and run from there.

```bash
rsync -a --exclude .git --exclude /README.md --exclude /.gitignore unlabeled/ rlch/ && cd rlch
python tests/test_d3_bot.py                    # CPU tests
python tools/train_d3_1v1.py --help            # GPU PPO trainer (Colab L4)
python tools/export_d3_bot.py --checkpoint ckpt/best.pt   # -> rlbot_d3_bot/model.pt
```

`rlbot_d3_bot/` is an RLBot v5 bot (`bot.toml`); install its
`requirements.txt`, export a model, then add the folder in RLBot.
