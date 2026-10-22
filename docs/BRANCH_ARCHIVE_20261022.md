# 开发分支归并与归档（D038，2026-10-22）

用户要求：“完成本轮后，把开发分支收拢到 dev，保留 main/dev，归档并清理冗余分支。”

本地、GitHub和实验服务器均已只保留 `main` / `dev`；当前工作分支为 `dev`。`dev` 快进42个提交，完整包含本轮P1/P2/P3成果 `3f48a2613970acddc461cf63e3b0bf68f5166efb`，随后追加本归档记录。没有改写提交历史或重新训练模型。

`main` 的远端提交保持 `e46d1685ffc3f65456f687cf996ee1b4233f47a1`；本地main从旧副本快进到这个既有提交。默认分支仍为main，仓库保持private，分支保护未改动。

## 已归档并删除的分支

所有原分支tip均为本轮成果的祖先，没有独有提交。先推送annotated tags并核对远端peeled SHA，再以原SHA条件原子删除五个命名远端分支，最后用 `git branch -d` 删除本地旧分支。服务器已经切到dev，旧work分支也已清理。

| 原分支 | 原tip | 可恢复tag |
|---|---|---|
| `research/course-literature-review` | `912e9eadaf5d780b464a353fc2c78fbe73df6da0` | `archive/2026-10-22/research/course-literature-review` |
| `research/literature-audit` | `dedba78d2ef5e0710f3d7c01b071e12154f4e427` | `archive/2026-10-22/research/literature-audit` |
| `research/p1-cpu-prep` | `283745947f504dd9e578eca50c0e4215a1d2f908` | `archive/2026-10-22/research/p1-cpu-prep` |
| `research/three-model-cpu-prep` | `5a8fb4fc6bdbc103ab47a9718185914b273fc582` | `archive/2026-10-22/research/three-model-cpu-prep` |
| `work/required-p1-p2` | `3f48a2613970acddc461cf63e3b0bf68f5166efb` | `archive/2026-10-22/work/required-p1-p2` |

## 恢复方法

例如恢复本轮完成时的工作分支：

```sh
git fetch origin --tags
git switch -c recovered/p3-hotspot archive/2026-10-22/work/required-p1-p2
```

原分支名、全部SHA、远端核验和服务器转移回执见 [归档清单](../research/archive/branches_20261022/archive_manifest.json) 与 [完成回执](../research/archive/branches_20261022/completion_receipt.json)。本机额外保存了清理前完整Git bundle：`.git/branch-archive/2026-10-22/before.bundle`；其SHA已记录，`git bundle verify`通过。bundle不提交到仓库，远端恢复使用已验证的tag。

## 文件与工作区保护

本地 `report/` 的14个文件及 `research/outputs/writing_20261020/` 的4个文件保持未跟踪，18份SHA均不变。服务器原227个改动/未跟踪文件逐一验证，226个已同步的实验文件与本轮提交完全一致后才登记并快进；独立脚本 `scripts/p1/fetch_course_weights.py` 保持未跟踪且SHA不变。未运行reset/clean，没有删除缓存、数据或模型权重。

服务器原HEAD仍停在28a6861，工作区已同步至3f48a26；本次通过Git bundle补齐对象，核对226个blob和完整tree后快进。原服务器缺少origin/main跟踪引用，依据实时GitHub SHA补齐；标准fetch规则保持不变。

P3实验源码、所有已冻结结果和既有交接文档保持原样，完成回执哈希链重新核验通过。本次只新增本说明及分支归档证据，因此历史结果中的work分支名称保留为当时的来源，不代表该分支仍活动。新的开发工作从dev继续。
