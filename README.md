# Qwen-VL Trajectory · 文本引导轨迹预测原型

[![CPU checks](https://github.com/aixiaoxin0410/qwen-vl-trajectory/actions/workflows/ci.yml/badge.svg)](https://github.com/aixiaoxin0410/qwen-vl-trajectory/actions/workflows/ci.yml)

将前视图像与驾驶指令接入冻结的 Qwen2.5-VL，通过可训练查询头回归未来 3 秒的 6 个轨迹点。

## nuScenes 实图实验

[独立实验分支和运行说明](scale_1000/README.md) · [三种子汇总](scale_1000/reference/metrics.csv) · [干预实验](scale_1000/reference/interventions.csv)

自定义驾驶日志隔离子集包含 1,000 条训练、200 条开发、300 条评估轨迹。过去两帧与当前帧独立提取特征。独立训练分轴模型，无文字时 ADE / FDE 为 1.353 / 2.721 米，加方向弱指令后为 1.344 / 2.644 米。横向终点绝对误差由 0.742 米降至 0.520 米，整体 ADE 差的配对区间覆盖零。方向由未来轨迹反推，只用于诊断。原始图片、位姿、权重和缓存没有放入仓库。

## 合成样例

![三种运动模式在未来三秒逐步展开](assets/trajectory_horizon.gif)

**动态演示：** 左转、直行、右转在同一 ego 坐标系中展开；每 0.5 秒一个轨迹点，播放时线性插值。

画廊中的轨迹来自合成位姿与项目实际规则函数，架构图为代码结构示意；完整数据和来源见 [轨迹 JSON](assets/trajectory_demo.json) 与 [生成清单](examples/demo_manifest.json)。

### 01 · 从全局位姿到当前车体坐标

![同一轨迹在全局与当前ego坐标下的对照](assets/coordinate_frames.png)

当前车体平移成为原点，再通过姿态旋转统一坐标；图中两个终点来自同一条轨迹。

### 02 · 把弱指令的保留与拒绝理由展示出来

![一致左转、低位移与方向冲突的规则对照](assets/instruction_audit.png)

位置折线与航向箭头共同解释判定：方向一致时保留左转，低位移或方向冲突时返回 uncertain。

### 03 · 冻结骨干与可训练轨迹头

![Qwen特征与轨迹查询头架构示意](assets/model_architecture.png)

图像和指令形成多模态记忆，6 个可学习 query 通过 Transformer Decoder 读取特征，再由 MLP 输出米制坐标。

## 直接运行展示

独立克隆本仓库后，在仓库根目录运行。轻量演示只依赖 NumPy 和 Pillow，不需要 GPU、nuScenes 或模型文件，不触发模型下载。建议使用 Python 3.11。

```bash
git clone https://github.com/aixiaoxin0410/qwen-vl-trajectory.git
cd qwen-vl-trajectory
python -m pip install -r requirements-demo.txt
python demo.py
python -m unittest discover -s tests -v
```

一次生成 4 张 PNG、1 个 GIF、[轨迹 JSON](assets/trajectory_demo.json) 和 [来源清单](examples/demo_manifest.json)。除上方画廊外，还包含 [静态规则总览](assets/trajectory_demo.png)。使用 `--output-dir /your/output` 可指定目录；`python visualize_gallery.py` 可单独重建新增的 3 张图和动图。

轨迹数据直接调用 `global_pose_to_current_ego()` 和 `classify_instruction()`。绘图入口 [visualize_gallery.py](visualize_gallery.py) 从这些输出读取坐标、规则理由和阈值，使用 NumPy + Pillow 绘制；GIF 为固定 31 帧，结果可以反复生成。

[GitHub Actions](.github/workflows/ci.yml) 在 Ubuntu 和 Windows 的 Python 3.11 环境安装轻量依赖、运行单元测试和演示，并上传 PNG / GIF / JSON 产物。徽章显示远程执行状态。

## 方案与实现

```text
nuScenes CAM_FRONT + ego poses
          │
          ├─ 全局位姿 → 当前 ego 坐标 → 6 × (x_forward, y_left)
          └─ 未来轨迹规则 → 弱指令 / 判定理由 / eligibility

当前图像 + 指令
          │
          ▼
Qwen2.5-VL-3B（冻结，提取 last_hidden_state）
          │
          ▼
LayerNorm + Linear → 6 个可学习 query → Transformer Decoder
          │
          ▼
坐标回归 MLP → [6, 2]，单位 m，时间点 0.5 / 1 / … / 3 s
```

| 模块 | 实现要点 |
| --- | --- |
| 数据与坐标 | 以当前 `CAM_FRONT` 对应的 ego pose 为锚点，`R_current.T @ (p_future - p_current)`；x 向前、y 向左；四元数顺序 w/x/y/z |
| 指令规则 | 末尾 3 点平均横移、末帧相对航向及净位移共同判定；低位移和方向冲突返回 uncertain |
| 数据筛选 | 6 个点逐一检查与 0.5 s 采样的偏差；可选车道连通性检查；训练加载器只使用 eligible 记录 |
| 轨迹头 | 默认 512 维、8 头、2 层 Transformer Decoder；Qwen 冻结，仅优化轨迹头 |
| 训练 | Smooth L1、AdamW、梯度累积、梯度裁剪、按验证 ADE 保存头部权重；末尾不足一组按实际样本数归一化 |
| 工程接口 | FastAPI `/health`、`/predict`；请求图像与指令，返回带坐标系和来源的结构化轨迹 |

地图检查只是对车道 token 的连通关系做粗筛选，不是路径规划、车道变更识别或碰撞检测；`map_consistent` 也不是安全性证明。

## 真实数据训练

建议另建 Python 3.10/3.11 环境，安装与 CUDA 匹配的 PyTorch / torchvision 后再安装完整依赖。`requirements.txt` 提供参考版本范围；本次只实测了轻量链路，未锁定或验证 GPU 训练环境。

```bash
python -m pip install -r requirements.txt

python prepare_nuscenes.py --dataroot /data/nuscenes --version v1.0-mini --split mini_train --output data/mini_train.jsonl --only-eligible
python prepare_nuscenes.py --dataroot /data/nuscenes --version v1.0-mini --split mini_val --output data/mini_val.jsonl --only-eligible

python train_remote.py --dataroot /data/nuscenes --train-jsonl data/mini_train.jsonl --val-jsonl data/mini_val.jsonl --validation-instruction-mode weak-oracle --epochs 10 --grad-accum 4 --output-dir outputs/traj_ckpt
```

数据与地图需按 nuScenes 官方流程单独获取；仓库不重新分发它们。缺地图时可显式加 `--no-map`，此时记录保留 `map_disabled`。mini 适合调试流程；正式实验请换为官方 train/val 场景划分，保留完整数据版本、配置与 checkpoint。训练入口会拒绝训练/验证场景重叠和重复样本。

每次训练需使用新的或空的 `--output-dir`。入口会在加载模型前拒绝已有产物的目录，避免新权重覆盖旧实验或不同运行的 history 混合；当前没有训练续跑功能。

### 弱指令与未来信息泄漏边界

nuScenes 并不在本项目中提供独立导航指令。当前脚本从未来轨迹生成 `future_trajectory_rule` 弱标签，输入和回归目标因此相关：

- 用于构造“在给定粗略意图下回归轨迹”的弱监督原型是明确的设计选择。
- 以相同方法生成验证指令时，必须标为 **weak-oracle 条件评估**。它不能代表从当前图像自主推断意图，也不能直接作为真实外部指令条件下的性能。
- 真实外部指令评测应从当前时刻可获得的用户输入或路线信息取指令，写入 `instruction_source=user_command` / `route_command`，记录其取得方式，再用 `--validation-instruction-mode external`；不得只改来源字段掩盖未来真值生成过程。
- 正式结论还需分别检查无文本/固定文本基线、直行和左右转分组、场景划分、指令来源与可达性。此仓库没有提供这些实验结果。

训练默认要求 external 验证来源；上面的原型命令主动声明 weak-oracle。输出的 `run_config.json`、`history.jsonl` 和 checkpoint metrics 保留该口径。

## 推理结果展示

必须先拥有用本项目训练出的可信 checkpoint；没有权重时，演示不会偷偷改用随机预测。

```bash
python remote_server.py --checkpoint outputs/traj_ckpt/best.pt --host 127.0.0.1 --port 8001
python local_client.py --url http://127.0.0.1:8001/predict --image /data/front.jpg --instruction "向左行驶" --output outputs/prediction.json
python visualize_prediction.py --input outputs/prediction.json --output outputs/prediction.png
```

服务默认只监听本机；远程 GPU 可通过 SSH 端口转发调用。服务是单进程串行推理原型。只读可信来源的权重。

`visualize_prediction.py` 也接受独立 JSON：声明 `coordinate_frame: current_ego_x_forward_y_left_m`，提供 `prediction_xy: [[x,y], …]` 共 6 点，可选 `future_xy` 绘制 GT；`synthetic` 必须如实标记。**把折线画出来不等于验证了模型效果。**

离线评估入口：

```bash
python evaluate_predictions.py --input outputs/predictions_with_gt.jsonl --protocol external --output outputs/metrics.json
```

每行是一个样本，包含 `sample_token`、`coordinate_frame`、`synthetic: false`、`instruction_source`、`prediction_xy` 和 `future_xy`，轨迹均为 [6,2] 米制坐标。ADE 是每点欧氏误差的平均，FDE 是末点欧氏误差，再对样本平均。评估器检查形状、有限值、重复 ID 与指令协议，拒绝合成数据混入真实报告；声明字段需要实验者如实填写。GT 与预测必须使用相同采样时刻和 ego 坐标系。

## 验证范围

根目录提供数据整理、模型结构、训练、HTTP 推理及可视化原型。实图离线实验位于独立的 `scale_1000/`，两者使用不同的特征输入与轨迹头配置。

| 已验证 | 尚未验证 |
| --- | --- |
| 坐标旋转/平移、四元数归一化与无效值、角度跨 ±180° | nuScenes 全数据预处理与地图覆盖情况 |
| 左右对称、低运动/冲突拒判、车道环路终止 | 全量训练大模型 |
| 冻结 Qwen、实图训练、按日志隔离与弱标签条件下的 ADE/FDE | 外部导航指令下的真实泛化与 HTTP 部署性能 |
| 末尾梯度累积组缩放、合成演示 PNG/JSON 重现 | 闭环驾驶、碰撞/舒适性指标、部署实时性 |

## 文件导航

下表列出原型入口，实图时序实验见 [scale_1000](scale_1000/)。

| 文件 | 用途 |
| --- | --- |
| [prepare_nuscenes.py](prepare_nuscenes.py) | nuScenes 数据、坐标与指令规则 |
| [trajectory_model.py](trajectory_model.py) | 多模态骨干和轨迹头 |
| [train_remote.py](train_remote.py) | 训练与验证 |
| [remote_server.py](remote_server.py) / [local_client.py](local_client.py) | HTTP 推理接口与客户端 |
| [trajectory_io.py](trajectory_io.py) | 数据记录和评估校验 |
| [demo.py](demo.py) / [visuals.py](visuals.py) / [visualize_gallery.py](visualize_gallery.py) | 合成演示、坐标与规则画廊、架构图及动图 |
| [visualize_prediction.py](visualize_prediction.py) / [evaluate_predictions.py](evaluate_predictions.py) | 真实结果检查入口 |
| [tests/](tests/) | 轻量测试 |
| [assets/](assets/) / [examples/](examples/) | 可复现展示图、轨迹数据和来源清单 |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Ubuntu / Windows CPU 检查 |

## 技术依据

- [Transformers 4.57.1 Qwen2.5-VL 文档](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl)：`Qwen2_5_VLModel` 输出 `last_hidden_state`，用于本项目的回归头输入。
- [Qwen2.5-VL-3B 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)：多模态消息、processor 和 `process_vision_info` 预处理示例。
- [nuScenes 官方 devkit](https://github.com/nutonomy/nuscenes-devkit)：sample / sample_data / ego_pose 读取及地图接口；[官方 split 定义](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/splits.py)用于按场景划分。

上述是依赖与接口参考，不表示这些上游项目认可或验证了本项目的轨迹预测效果。
