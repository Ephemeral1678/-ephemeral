# 上游代码记录

- 仓库：<https://github.com/gaoyuezhou/dino_wm>
- 分支：main
- commit：`0a9492fa12044b852ae9e001cc74604b79c8bb0c`
- 克隆日期：2026-12-03
- 克隆方式：`git clone --depth 1 --single-branch`

## 使用原则

- `02_external/dino_wm/` 是只读参考，不在里面直接改代码。
- 复现配置放在 `03_reproduction/configs/`。
- 改进代码放在 `04_improvement/src/`。
- 如果确实需要改官方代码，先在外部仓库改，再用
  `git -C 02_external/dino_wm diff > 04_improvement/patches/xxx.patch`
  留档，然后还原官方仓库。
