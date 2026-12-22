#!/usr/bin/env python3
"""Persistent BLASt3R inference worker; stdout is a JSON-lines protocol."""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image


def make_view(image_rgb, size, image_api):
    ImgNorm, resize_and_crop, tokenize, xy_grid = image_api
    image = Image.fromarray(image_rgb).convert("RGB")
    image, transform = resize_and_crop(
        image, size=size, patch_size=16, return_transform=True
    )
    tensor = ImgNorm(image)
    height, width = tensor.shape[1:]
    view = {
        "img": tokenize(tensor, 16, chan_dim=-3),
        "true_shape": np.asarray((height, width), dtype=np.int32),
        "patch_size": np.int32(16),
        "token_pos": xy_grid(width // 16, height // 16).reshape(-1, 2)[:, [1, 0]].astype(np.float32),
        "has_foreground_mask": np.asarray(False),
    }
    return view, transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight-path", required=True)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--flow-score-threshold", type=float, default=0.05)
    parser.add_argument("--sample-stride", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    try:
        with contextlib.redirect_stdout(sys.stderr):
            from blast3r.image import ImgNorm, resize_and_crop, tokenize
            from blast3r.inference.loading import load_match_model
            from blast3r.inference.tracks import OnlineMatcher
            from blast3r.utils.geometry import xy_grid

            model = load_match_model(args.weight_path, device=args.device)()
        if model[1] is None:
            raise RuntimeError("Checkpoint has no retrieval model; install ee-blast3r dependencies")
        image_api = (ImgNorm, resize_and_crop, tokenize, xy_grid)
        print(json.dumps({"ready": True}), flush=True)
    except Exception as exc:
        print(json.dumps({"ready": False, "error": repr(exc)}), flush=True)
        return 1

    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "quit":
                break
            with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
                images = []
                transforms = []
                for key in ("image0", "image1"):
                    raw = base64.b64decode(request[key])
                    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError(f"Could not decode {key}")
                    view, transform = make_view(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.input_size, image_api)
                    images.append(view)
                    transforms.append(transform)

                height, width = map(int, images[0]["true_shape"])
                n_tokens = height * width // (16 * 16)
                online = OnlineMatcher(model, 2, n_tokens, 16, args.device)
                first = online.batch_view(images[0])
                online(first, "none", 1)
                if online.flow_mode != "flow_from_src":
                    raise ValueError(f"Unsupported dense flow direction {online.flow_mode}")
                second = online.batch_view(images[1])
                _, db_nums, _, (flow, score) = online(second, "none", 1)
                if len(db_nums) != 1 or int(db_nums[0]) != 0:
                    raise RuntimeError(f"Expected a flow to image0, got indices {db_nums}")
                flow = flow.detach().float().cpu().numpy()
                score = score.detach().float().cpu().numpy()
                # OnlineMatcher keeps a leading batch/target-view dimension.
                if flow.ndim == 4:
                    flow = flow[0]
                if score.ndim == 3:
                    score = score[0]

                stride = max(1, args.sample_stride)
                grid_y, grid_x = np.mgrid[0:flow.shape[0]:stride, 0:flow.shape[1]:stride]
                target_xy = flow[::stride, ::stride]
                confidence = score[::stride, ::stride]
                valid = (
                    np.isfinite(target_xy).all(axis=-1)
                    & np.isfinite(confidence)
                    & (confidence >= args.flow_score_threshold)
                    & (target_xy[..., 0] >= 0)
                    & (target_xy[..., 0] < width)
                    & (target_xy[..., 1] >= 0)
                    & (target_xy[..., 1] < height)
                )
                src_model = target_xy[valid]
                tgt_model = np.stack((grid_x[valid] + 0.5, grid_y[valid] + 0.5), axis=-1).astype(np.float32)
                src_h = np.concatenate((src_model, np.ones((len(src_model), 1), np.float32)), axis=1)
                tgt_h = np.concatenate((tgt_model, np.ones((len(tgt_model), 1), np.float32)), axis=1)
                src_xy = (np.linalg.inv(transforms[0]) @ src_h.T).T[:, :2]
                tgt_xy = (np.linalg.inv(transforms[1]) @ tgt_h.T).T[:, :2]
                matches = np.concatenate((src_xy, tgt_xy), axis=1).astype(float).tolist()
                result = {"matches": matches}
                if request.get("return_dense", False):
                    # `flow` is indexed on image1's model grid and stores
                    # absolute target coordinates in image0's model grid.
                    dense = io.BytesIO()
                    np.savez_compressed(
                        dense,
                        flow=flow.astype(np.float32),
                        score=score.astype(np.float32),
                        transform0=np.asarray(transforms[0], dtype=np.float32),
                        transform1=np.asarray(transforms[1], dtype=np.float32),
                        shape0=np.asarray(images[0]["true_shape"], dtype=np.int32),
                        shape1=np.asarray(images[1]["true_shape"], dtype=np.int32),
                        direction=np.asarray([1, 0], dtype=np.int32),
                    )
                    result["dense_npz"] = base64.b64encode(dense.getvalue()).decode("ascii")
            print(json.dumps(result), flush=True)
        except Exception as exc:
            print(json.dumps({"error": repr(exc)}), flush=True)
        finally:
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
