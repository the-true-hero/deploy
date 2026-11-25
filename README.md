# truehero 部署

你需要提供 S3 兼容的对象存储服务用于存放图片（Docker Compose 中默认部署了 SeaweedFS），以及部署用于向量嵌入的 [the-true-hero/embed_worker](https://github.com/the-true-hero/embed_worker)，除此之外，还依赖 redis 和 qdrant。

整套服务的 Compose 配置放在独立的 `deploy/` 仓库。将 `deploy/`、`backend/` 和 `frontend/` 检出到同一个目录，以下命令在该共同上层目录执行。

Redis、Qdrant 和 SeaweedFS 默认将数据分别保存在 `deploy/data/redis/`、`deploy/data/qdrant/` 和 `deploy/data/seaweedfs/`。可用 `REDIS_DATA_DIR`、`QDRANT_DATA_DIR` 和 `SEAWEED_DATA_DIR` 指定数据目录。

如果使用 SeaweedFS，先在实际的 SeaweedFS 数据目录配置 S3 认证。以下命令使用默认路径。

```bash
mkdir -p deploy/data/seaweedfs
cat > deploy/data/seaweedfs/s3.json <<'JSON'
{
  "identities": [
    {
      "name": "truehero",
      "credentials": [
        {
          "accessKey": "truehero",
          "secretKey": "REPLACE_WITH_YOUR_SECRET_KEY"
        }
      ],
      "actions": ["Admin", "Read", "Write", "List", "Tagging"]
    }
  ]
}
JSON
```

在 `backend/.env` 中配置 `AWS_ACCESS_KEY_ID` 和 `AWS_SECRET_ACCESS_KEY`，backend 和 embed worker 会使用同一组凭据。若已有自订的相对数据路径，请改成相对于 `deploy/` 的路径，或使用绝对路径。

更多环境变量参见 [compose.yaml](compose.yaml)。

### 纯 CPU 特征提取

在 `.env` 中设置 `DEVICE=cpu`（可按需调整 `TORCH_THREADS`、`PREPROCESS_WORKERS`、`INFERENCE_CONCURRENCY` 和 `FEATURE_TASK_CONCURRENCY`）。

若宿主机未安装 NVIDIA Container Toolkit，还需去掉 `compose.yaml` 中 `embed-worker` 的 `deploy.resources.reservations.devices` GPU 预留配置）。

### SSCD Center 搜索

> 参考 <https://github.com/facebookresearch/sscd-copy-detection#using-sscd-descriptors>，权衡之后使用 Centered 后处理。

默认部署使用 `images` 集合的 `center` 向量执行 Top-K。启动前，将该集合
对应的均值文件放在 `deploy/data/sscd_center_mean.npz`。
均值文件包含 `model` 和 512 维 `mean`。

## 生成所需的均值

在部署主机安装 `qdrant-client>=1.17,<2` 和 `numpy`，然后从 `backend/` 和
`deploy/` 的共同上层目录运行：

```sh
PYTHONPATH=backend OPENBLAS_NUM_THREADS=1 python deploy/generate_sscd_postprocess.py
```

具体见 [generate_sscd_postprocess.py](generate_sscd_postprocess.py)。
