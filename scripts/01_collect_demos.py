#!/usr/bin/env python3
"""
[Step 01] SO-101 Sim-to-Real: Active Search & Pick Multi-Environment Dataset Collector (v2)
===========================================================================================
`scripts/core/` 공용 모듈(`env_manager`, `search_and_pick_policy`, `dataset_recorder`)을
오케스트레이션하여 아래 개선 사항이 적용된 능동 시각 탐색 시연 데이터를 수집합니다:
  - 4(R) x 3(Theta) = 12셀 성공 카운트 기반 균등 수집 (Quota Sampler)
  - 원거리 확장 (기본 R=0.200 ~ env.cfg['r_max_collect']=0.400m)
  - Approach(Pre-Hover / Pre-Grasp) 독립 지터 + Pre-Hover 폐루프 시각 재정렬
  - 파지 실패 시 자동 재시도 복구(max_retries=2) + 의도적 1차 빗나감 시연(기본 20%)
  - 재시도/단계 경계 메타데이터 HDF5 기록 (t_search_end, t_retry_start, t_final_grasp_done, t_place_start)

[실행 예시]
  1) GUI 동작 확인 (5개, 의도적 재시도 포함):
     bash scripts/01_collect_demos.sh --env real_wall_twin_aligned --out_subdir pilot_gui --num_episodes 5 --no_cube_count 1 --intentional_miss_ratio 0.40

  2) 본 수집 180개 (큐브 12셀 x 13 = 156 + No-Cube 24, 20% 재시도, 무화면 고속):
     bash scripts/01_collect_demos.sh --headless --env real_wall_twin_aligned --out_subdir real_wall_twin_aligned_v2 --num_episodes 180 --no_cube_count 24 --intentional_miss_ratio 0.20
"""

import os
import sys
import argparse
import asyncio
import traceback
import numpy as np

# -----------------------------------------------------------------------------
# 0. 경로 및 환경 초기화
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.getcwd(), "scripts")
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)
CORE_DIR = os.path.join(SCRIPT_DIR, "core")

for p in (CORE_DIR, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from env_configs import ENV_REGISTRY
from dataset_recorder import HDF5DatasetRecorder

# Standalone (Headless / Terminal) 모드 지원
is_kit_gui = "omni.kit.app" in sys.modules
simulation_app = None

parser = argparse.ArgumentParser(description="SO-101 Multi-Environment Active Search Data Collector (v2)")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless without GUI")
parser.add_argument("--env", type=str, default="domain_rand", choices=list(ENV_REGISTRY.keys()), help="Environment preset name")
parser.add_argument("--usd", type=str, default=None, help="Optional custom USD stage path")
parser.add_argument("--output_dir", type=str, default=os.path.join(WORKSPACE_DIR, "Robot_Arm_Project/data/so101_active_search"), help="Root output directory")
parser.add_argument("--out_subdir", type=str, default=None, help="Output subfolder name under output_dir (default: --env)")
parser.add_argument("--num_episodes", type=int, default=180, help="Target total number of succeeded episodes to save")
parser.add_argument("--mode", type=str, default="random", choices=["random", "dense"], help="Sampling mode (kept for CLI compatibility)")
parser.add_argument("--random_yaw", action="store_true", default=True, help="Randomize cube yaw rotation (+-15 deg)")
parser.add_argument("--no_cube_ratio", type=float, default=0.133, help="Ratio of No-Cube negative sweep demos (used if --no_cube_count omitted)")
parser.add_argument("--no_cube_count", type=int, default=None, help="Exact number of No-Cube negative sweep demos (overrides --no_cube_ratio)")
parser.add_argument("--r_min", type=float, default=0.200, help="Minimum cube spawn radius [m]")
parser.add_argument("--r_max", type=float, default=None, help="Maximum cube spawn radius [m] (default: env cfg r_max_collect or 0.400)")
parser.add_argument("--intentional_miss_ratio", type=float, default=0.20, help="Fraction of cube episodes with intentional 1st-attempt miss + retry")
parser.add_argument("--max_retries", type=int, default=2, help="Max grasp retry attempts after a failed lift")
parser.add_argument("--disable_approach_jitter", action="store_true", default=False, help="Disable independent Pre-Hover/Pre-Grasp approach jitter")
parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified cell sampling")

if not is_kit_gui:
    args, _ = parser.parse_known_args()
    from isaacsim.simulation_app import SimulationApp

    usd_to_open = args.usd if args.usd else ENV_REGISTRY[args.env]["usd_path"]
    simulation_app = SimulationApp({"headless": args.headless})

    import omni.usd
    omni.usd.get_context().open_stage(usd_to_open)
else:
    args = parser.parse_args([])

# SimulationApp 구동 후 Omniverse 의존 모듈 import
from env_manager import EnvironmentManager
from search_and_pick_policy import ActiveSearchPolicy
from domain_randomizer import DomainRandomizer

import omni.timeline
import omni.usd
import omni.kit.app

try:
    from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
except ImportError:
    from omni.isaac.motion_generation import LulaKinematicsSolver

URDF_PATH = os.path.join(WORKSPACE_DIR, "so101_dual_cam.urdf")
DESC_YAML = os.path.join(WORKSPACE_DIR, "motion_policy_configs/so101/so101_robot_description.yaml")

timeline = omni.timeline.get_timeline_interface()

if is_kit_gui:
    global _active_collect_task, _collect_stop_sub
    for t_name in ["_active_collect_task", "_active_scan_pick_task"]:
        if t_name in globals() and globals()[t_name] and not globals()[t_name].done():
            globals()[t_name].cancel()

    def _on_timeline_stop(e):
        if e.type == int(omni.timeline.TimelineEventType.STOP):
            global _active_collect_task
            if "_active_collect_task" in globals() and _active_collect_task and not _active_collect_task.done():
                _active_collect_task.cancel()
                print("[TIMELINE] Stop pressed: Data collection halted immediately.")

    _collect_stop_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(
        _on_timeline_stop, name="collect_stop_listener"
    )


def _is_valid_xy(x_v, y_v, env_cfg):
    safe_x = env_cfg.get("table_safe_x") if env_cfg else None
    safe_y = env_cfg.get("table_safe_y") if env_cfg else None
    box_pos = env_cfg.get("box_pos") if env_cfg else None
    box_excl = float(env_cfg.get("box_exclusion_dist", 0.145)) if env_cfg else 0.145
    if safe_x and not (safe_x[0] <= x_v <= safe_x[1]):
        return False
    if safe_y and not (safe_y[0] <= y_v <= safe_y[1]):
        return False
    if box_pos is not None:
        if np.hypot(x_v - float(box_pos[0]), y_v - float(box_pos[1])) < box_excl:
            return False
    return True


def _build_4x3_cells(r_min: float, r_max: float):
    r_edges = np.linspace(r_min, r_max, 5)
    r_bins = [(float(r_edges[i]), float(r_edges[i + 1])) for i in range(4)]
    th_bins = [(-52.0, -18.0), (-18.0, 18.0), (18.0, 45.0)]
    cells = []
    for ri, rb in enumerate(r_bins):
        for ti, tb in enumerate(th_bins):
            cells.append({"id": ri * 3 + ti, "ri": ri, "ti": ti, "rb": rb, "tb": tb})
    return cells, r_bins, th_bins


def _sample_point_in_cell(cell, env_cfg, rng, use_random_yaw=True, max_tries=200):
    rb, tb = cell["rb"], cell["tb"]
    for _ in range(max_tries):
        r_val = float(rng.uniform(rb[0], rb[1]))
        deg_val = float(rng.uniform(tb[0], tb[1]))
        rad_val = np.radians(deg_val)
        x_val = float(r_val * np.cos(rad_val))
        y_val = float(r_val * np.sin(rad_val))
        if _is_valid_xy(x_val, y_val, env_cfg):
            yaw_val = float(rng.uniform(-15.0, 15.0)) if use_random_yaw else 0.0
            return x_val, y_val, yaw_val, r_val, deg_val
    return None


async def run_data_collection_pipeline():
    """4x3 성공 카운트 기반 균등 수집 + Approach 지터 + 재시도 복구 메인 파이프라인"""
    try:
        app = omni.kit.app.get_app()
        rng = np.random.RandomState(args.seed)
        np.random.seed(args.seed)

        if not timeline.is_playing():
            timeline.play()
        for _ in range(20):
            await app.next_update_async()

        env = EnvironmentManager(env_name=args.env, custom_usd_path=args.usd, img_w=640, img_h=480)
        env.ensure_initialized()

        r_min = float(args.r_min)
        r_max = float(args.r_max) if args.r_max is not None else float(env.cfg.get("r_max_collect", 0.400))
        out_subdir = args.out_subdir if args.out_subdir else args.env
        env_output_dir = os.path.join(args.output_dir, out_subdir)

        total_target = int(max(1, args.num_episodes))
        if args.no_cube_count is not None:
            no_cube_target = int(np.clip(args.no_cube_count, 0, total_target))
        else:
            no_cube_target = int(round(total_target * float(np.clip(args.no_cube_ratio, 0.0, 1.0))))
        cube_target = total_target - no_cube_target

        cells, r_bins, th_bins = _build_4x3_cells(r_min, r_max)
        # 실제 테이블/상자 제약 하에서 샘플 가능한 셀만 활성화
        cell_feasible = [(_sample_point_in_cell(c, env.cfg, rng, use_random_yaw=False, max_tries=400) is not None) for c in cells]
        active_ids = [c["id"] for c in cells if cell_feasible[c["id"]]]
        if not active_ids:
            raise RuntimeError(f"No reachable spawn cells in R=[{r_min:.3f}, {r_max:.3f}] for env={args.env}")

        cell_quota = [0] * len(cells)
        cell_done = [0] * len(cells)
        cell_consec_fail = [0] * len(cells)
        cell_disabled = [not cell_feasible[i] for i in range(len(cells))]

        assign_order = [int(x) for x in rng.permutation(active_ids)]
        for k in range(cube_target):
            cell_quota[assign_order[k % len(assign_order)]] += 1

        # 의도적 1차 빗나감 할당량 (셀별 균등 분배)
        miss_target = int(round(cube_target * float(np.clip(args.intentional_miss_ratio, 0.0, 1.0))))
        cell_miss_quota = [0] * len(cells)
        cell_miss_done = [0] * len(cells)
        for k in range(miss_target):
            cell_miss_quota[assign_order[k % len(assign_order)]] += 1

        use_randomizer = bool(ENV_REGISTRY[args.env].get("randomize", False)) and (env.room_builder is None)
        randomizer = DomainRandomizer(stage=env.stage) if use_randomizer else None
        box_xy = (0.0, 0.28)
        if randomizer is not None:
            box_tr = omni.usd.get_world_transform_matrix(env.box_prim).ExtractTranslation()
            box_xy = (float(box_tr[0]), float(box_tr[1]))

        print("\n" + "=" * 84)
        print(">>> [DATA COLLECTION v2] Quota-Based 4x3 Active Search + Jitter + Retry Collector")
        print(f"  • Environment:       {args.env} -> Output: {env_output_dir}")
        print(f"  • Target Saved:      {total_target} (Cube={cube_target} across {len(active_ids)}/12 cells, No-Cube={no_cube_target})")
        print(f"  • Radius Range:      R=[{r_min:.3f}, {r_max:.3f}]m | Bins: {[(round(a,3), round(b,3)) for a,b in r_bins]}")
        print(f"  • Approach Jitter:   {'OFF' if args.disable_approach_jitter else 'ON'} | Max Retries: {args.max_retries} | Intentional Miss: {miss_target}/{cube_target} ({miss_target/max(1,cube_target)*100:.1f}%)")
        print("=" * 84)

        kinematics_solver = LulaKinematicsSolver(robot_description_path=DESC_YAML, urdf_path=URDF_PATH)
        policy = ActiveSearchPolicy(kinematics_solver=kinematics_solver)
        recorder = HDF5DatasetRecorder(output_dir=env_output_dir)

        # 기존 에피소드 덮어쓰기 방지
        existing_eps = [
            f for f in (os.listdir(env_output_dir) if os.path.exists(env_output_dir) else [])
            if f.startswith("episode_") and f.endswith(".hdf5")
        ]
        max_existing_idx = -1
        for fname in existing_eps:
            try:
                idx_val = int(fname[len("episode_") : -len(".hdf5")])
                if idx_val > max_existing_idx:
                    max_existing_idx = idx_val
            except ValueError:
                pass
        start_ep_idx = max_existing_idx + 1
        if start_ep_idx > 0:
            print(f"[APPEND MODE] 기존 데이터({len(existing_eps)}개) 보존 -> episode_{start_ep_idx:04d}.hdf5 부터 이어서 저장합니다.")

        def _reallocate_quota(from_cid: int):
            rem = cell_quota[from_cid] - cell_done[from_cid]
            rem_miss = cell_miss_quota[from_cid] - cell_miss_done[from_cid]
            cell_quota[from_cid] = cell_done[from_cid]
            cell_miss_quota[from_cid] = cell_miss_done[from_cid]
            cell_disabled[from_cid] = True
            elig = [i for i in range(len(cells)) if not cell_disabled[i]]
            if not elig:
                return
            for k in range(max(0, rem)):
                cell_quota[elig[k % len(elig)]] += 1
            for k in range(max(0, rem_miss)):
                cell_miss_quota[elig[k % len(elig)]] += 1
            print(f"  [REALLOC] Cell {from_cid} disabled after consecutive failures -> redistributed {max(0, rem)} quota to neighbors.")

        success_count = 0
        cube_done = 0
        no_cube_done = 0
        search_count = 0
        retry_ep_count = 0
        total_retry_cnt = 0
        int_miss_saved = 0
        attempts = 0
        max_total_attempts = max(total_target * 3, total_target + 30)

        while success_count < total_target and attempts < max_total_attempts:
            if not timeline.is_playing():
                print("[COLLECTION HALTED] Timeline was stopped.")
                break

            attempts += 1

            # No-Cube 데모를 균등 간격으로 인터리브
            need_no_cube = (no_cube_done < no_cube_target)
            need_cube = (cube_done < cube_target)
            if not need_cube and not need_no_cube:
                break

            target_nc_ratio = no_cube_target / float(max(1, total_target))
            cur_nc_ratio = no_cube_done / float(max(1, success_count + 1))
            is_no_cube_ep = need_no_cube and ((not need_cube) or (cur_nc_ratio < target_nc_ratio - 1e-6))

            chosen_cell = None
            do_int_miss = False
            x_sp, y_sp, yaw_sp, r_sp, theta_sp = -0.50, -0.50, 0.0, 0.0, 0.0

            if is_no_cube_ep:
                print(f"\n>>> [Saved {success_count:03d}/{total_target:03d} | Try #{attempts:03d}] NO-CUBE Negative Demo")
                env.reset_cube_pose(-0.50, -0.50, z_val=-0.20, yaw_deg=0.0)
            else:
                # 달성률이 가장 낮은 활성 셀 선택 (동률 랜덤 타이브레이크)
                elig = [i for i in range(len(cells)) if (not cell_disabled[i]) and (cell_done[i] < cell_quota[i])]
                if not elig:
                    elig = [i for i in range(len(cells)) if not cell_disabled[i]]
                if not elig:
                    print("[ERROR] All cells disabled. Stopping collection.")
                    break
                ratios = np.array([cell_done[i] / max(1, cell_quota[i]) for i in elig], dtype=np.float64)
                min_ratio = ratios.min()
                tied = [elig[j] for j in range(len(elig)) if abs(ratios[j] - min_ratio) < 1e-9]
                cid = int(tied[int(rng.randint(0, len(tied)))])
                chosen_cell = cells[cid]

                samp = _sample_point_in_cell(chosen_cell, env.cfg, rng, use_random_yaw=args.random_yaw)
                if samp is None:
                    _reallocate_quota(cid)
                    continue
                x_sp, y_sp, yaw_sp, r_sp, theta_sp = samp

                # 해당 셀에 의도적 1차 빗나감 할당량이 남아 있으면 확률/선행 비례 선택
                rem_cell = max(1, cell_quota[cid] - cell_done[cid])
                rem_miss = max(0, cell_miss_quota[cid] - cell_miss_done[cid])
                if rem_miss > 0 and (rng.rand() < (rem_miss / rem_cell)):
                    do_int_miss = True

                tag_m = " | INT-MISS" if do_int_miss else ""
                print(
                    f"\n>>> [Saved {success_count:03d}/{total_target:03d} | Try #{attempts:03d}] "
                    f"Cell(R{chosen_cell['ri']},T{chosen_cell['ti']}) {cell_done[cid]}/{cell_quota[cid]} | "
                    f"R={r_sp:.3f}m, Th={theta_sp:+.1f}°, Yaw={yaw_sp:+.1f}°{tag_m}"
                )
                env.reset_cube_pose(x_sp, y_sp, z_val=0.015, yaw_deg=yaw_sp)

            if env.room_builder is not None:
                env.room_builder.randomize_episode(cube_prim_path=env.cfg["cube_prim"])
            elif randomizer is not None:
                randomizer.randomize_lighting(intensity_range=(1000.0, 2400.0), temp_range=(3800.0, 6500.0), rotate=True)
                randomizer.randomize_table_texture(mode="white_dominant")
                randomizer.randomize_cube_material(cube_prim_path=env.cfg["cube_prim"])
                randomizer.spawn_distractors(
                    num_objects=int(np.random.randint(1, 4)),
                    cube_pos=(x_sp, y_sp),
                    box_pos=box_xy,
                    min_dist=0.07,
                )
                randomizer.spawn_background_props(num_props=int(np.random.randint(4, 8)), safe_radius=0.40)
                randomizer.set_robot_arm_3d_printed_color(color_rgb=(0.06, 0.25, 0.78), jitter=0.03)

            recorder.reset_buffer()
            for _ in range(15):
                await app.next_update_async()

            success, search_trig, est_xy, err_mm, details = await policy.execute_search_and_pick(
                env=env,
                true_cube_x=x_sp,
                true_cube_y=y_sp,
                step_callback=recorder.record_step,
                no_cube_mode=is_no_cube_ep,
                enable_approach_jitter=not args.disable_approach_jitter,
                max_retries=args.max_retries,
                intentional_miss=do_int_miss,
                return_details=True,
            )

            if success:
                metadata = {
                    "env_name": args.env,
                    "cube_spawn_xy": np.array([-0.50, -0.50] if is_no_cube_ep else [x_sp, y_sp], dtype=np.float32),
                    "cube_yaw_deg": float(0.0 if is_no_cube_ep else yaw_sp),
                    "search_triggered": bool(search_trig),
                    "no_cube": bool(is_no_cube_ep),
                    "stereo_error_mm": float(err_mm),
                    "success": True,
                    "retry_count": int(details["retry_count"]),
                    "intentional_miss": bool(details["intentional_miss_used"]),
                    "approach_jitter_mm": float(details["approach_jitter_mm"]),
                    "t_search_end": int(details["t_search_end"]),
                    "t_retry_start": int(details["t_retry_start"]),
                    "t_final_grasp_done": int(details["t_final_grasp_done"]),
                    "t_place_start": int(details["t_place_start"]),
                    "cell_r_bin": int(-1 if is_no_cube_ep else chosen_cell["ri"]),
                    "cell_th_bin": int(-1 if is_no_cube_ep else chosen_cell["ti"]),
                }
                save_idx = start_ep_idx + success_count
                save_res = recorder.save_to_hdf5(save_idx, metadata=metadata)
                if save_res:
                    save_path, steps, mb = save_res
                    success_count += 1
                    if search_trig:
                        search_count += 1
                    if is_no_cube_ep:
                        no_cube_done += 1
                        tag = "NO-CUBE"
                    else:
                        cube_done += 1
                        cid = chosen_cell["id"]
                        cell_done[cid] += 1
                        cell_consec_fail[cid] = 0
                        if details["intentional_miss_used"]:
                            cell_miss_done[cid] += 1
                            int_miss_saved += 1
                        if details["retry_count"] > 0:
                            retry_ep_count += 1
                            total_retry_cnt += int(details["retry_count"])
                        tag = f"Err:{err_mm:.1f}mm | Retries:{details['retry_count']} | Jitter:{details['approach_jitter_mm']:.1f}mm"
                    print(f"  └─ [SAVED] {os.path.basename(save_path)} | Steps:{steps} ({steps/50.0:.1f}s) | {mb:.1f}MB | {tag}")
            else:
                recorder.reset_buffer()
                if not is_no_cube_ep and chosen_cell is not None:
                    cid = chosen_cell["id"]
                    cell_consec_fail[cid] += 1
                    if cell_consec_fail[cid] >= 8:
                        _reallocate_quota(cid)
                print(f"  └─ [DISCARDED] Episode failed (try #{attempts}). Cell quota remains unfilled; will re-sample.")

        # 최종 수집 리포트
        print("\n" + "=" * 84)
        print(">>> [DATA COLLECTION v2 COMPLETE]")
        print(f"  • Environment / Out:  {args.env} -> {env_output_dir}")
        print(f"  • Saved / Target:     {success_count} / {total_target} (Attempts={attempts}, PassRate={success_count/max(1,attempts)*100:.1f}%)")
        print(f"  • Cube / No-Cube:     {cube_done} / {no_cube_done}")
        print(f"  • Active Search Used: {search_count} / {success_count}")
        print(f"  • Retry Episodes:     {retry_ep_count} / {max(1, cube_done)} ({retry_ep_count/max(1,cube_done)*100:.1f}%, intentional_miss={int_miss_saved}, total_retries={total_retry_cnt})")
        print("\n[4x3 (R x Theta) Succeeded Quota Table]")
        for ri, rb in enumerate(r_bins):
            row_parts = []
            for ti, tb in enumerate(th_bins):
                cid = ri * 3 + ti
                flag = "X" if cell_disabled[cid] else f"{cell_done[cid]:2d}/{cell_quota[cid]:2d}"
                row_parts.append(f"Th[{tb[0]:+.0f},{tb[1]:+.0f}): {flag} (m={cell_miss_done[cid]})")
            print(f"  R[{rb[0]:.2f},{rb[1]:.2f}): " + " | ".join(row_parts))
        print("=" * 84 + "\n")

    except Exception as e:
        print(f"[ERROR in run_data_collection_pipeline]: {e}")
        traceback.print_exc()


if simulation_app is not None:
    task = asyncio.ensure_future(run_data_collection_pipeline())
    while not task.done():
        simulation_app.update()
    simulation_app.close()
else:
    _active_collect_task = asyncio.ensure_future(run_data_collection_pipeline())
