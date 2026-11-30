# Step-5 Preview EXL3 release

This workflow publishes the verified Step-5 Preview EXL3 checkpoint. The public model repository includes the model card, original license texts and, after publication, the weights and their per-file SHA-256 checksums. [Hugging Face model](https://huggingface.co/SUGE212/Step-5-Preview-EXL3-184GB)

The publisher checks the conversion record for 2,449 source tensors and 602,972,927,296 source parameters. It sums the stored weight files and enforces a limit of 183,727,012,568 bytes. It reads and hashes each shard, stages verified files on the model repository's `release-staging` branch, publishes the complete checkpoint to `main` in a single commit, and verifies the public sizes and checksums.

The GitHub Actions workflow uses short-lived Hugging Face trusted-publisher tokens. Its source token is read-only and its destination token is scoped to the public model repository. Both grants are pinned to `main` and `.github/workflows/publish.yml`. The source bucket identifier is supplied through the `HF_SOURCE_BUCKET` repository secret. The workflow runs on manual dispatch and can reuse verified shards after an interrupted transfer.
