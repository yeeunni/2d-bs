# 2D-DBS-plane (2D-DBS 통합본의 복사본 + 평면 정렬 실험 기능)


## 실행 (hybrid depth: 학습 → 렌더·메시 → 지표)

hybrid depth는 창 마스크 안에서는 median depth, 밖에서는 expected depth를 surface depth로 쓴다.

- 학습할 때 `--hybrid_depth --depth_ratio 0`과 마스크 옵션(`--plane_mask_dir`, `--window_surfaces`)을 같이 줘야 한다. 하나라도 빠지면 `train.py`가 시작하자마자 멈춘다.
- `render.py`, `extract_mesh.py`, `metrics.py`는 학습 때 저장된 `cfg_args`에서 hybrid 설정을 읽는다. 그래서 hybrid 인자를 다시 줄 필요가 없다.

아래는 van 장면 예시다.

```bash
conda activate /home/ipsl/yeeun/2dbeta_mcmc/.conda/envs/2dbeta
cd /home/ipsl/YeeTae/2D-DBS-window-hybrid
bash scripts/build_ext.sh          # 처음 한 번: CUDA 확장 빌드

D=/mnt/data/2/yeeun/2dbeta_mcmc/dataset/van
MASKS=/mnt/data/2/yeeun/2dbeta_yt/window_20261111/masks_final/masks   # 창 id 마스크 (0 = 없음, k = k번 창)
SURF=/mnt/data/2/yeeun/2dbeta_yt/edges_20261114/fit/surfaces.json     # 창별 곡면
M=/mnt/data/2/yeeun/2dbeta_yt/hybrid_van                              # 출력 폴더

# 1) 학습
python train.py -s $D -m $M -r 2 --eval --cap_max 2480337 --seed 0 --data_device cpu \
  --depth_ratio 0 --hybrid_depth \
  --plane_mask_dir $MASKS --window_surfaces $SURF \
  --lambda_plane_prior 0.01 --lambda_plane_depth 0.1 --lambda_plane_hinge 0.5 \
  --plane_prior_start 1000 --plane_prior_ramp 2000 --pn_start 1000 --pn_ramp 2000 \
  --pd_start 1000 --pd_ramp 2000 --hinge_start 1000 --hinge_ramp 2000

# 2) 테스트 시점 렌더 + TSDF 메시
python render.py -m $M --skip_train --depth_range radius

# 3) 지표 (PSNR / SSIM / LPIPS, 마스크 안·밖 PSNR)
python metrics.py -m $M
```

- 출력 파일:
  - `$M/test/ours_30000/`: 렌더 이미지와 `vis/`(깊이·노말)
  - `$M/mesh/fuse_post.ply`: 메시
  - `$M/metrics.json`: 지표
- 메시만 다시 뽑으려면 `python extract_mesh.py -m $M --depth_range radius`를 쓴다.
- `--depth_range radius`는 van처럼 바깥에서 가운데를 보고 찍은 장면에 쓴다(깊이 한계 = 카메라 반경 × 2). 실내(방) 장면은 이 옵션을 빼고 기본값 `render`를 쓴다.
- `metrics.py`는 따로 지정하지 않으면 학습 때 쓴 마스크로 마스크 안·밖 PSNR을 잰다.

## 주요 인자

출처: KMT = mintae 코드, 2dbeta = yeeun 코드, 공통 = 두 코드에 같이 있음, 통합 = 합치면서 추가.
KMT 인자 네 개(`--death`, `--sample_by`, `--lobe_init`, `--kernel`)의 기본값 아닌 값은 DBS 원식이고, `gauss`를 뺀 셋은 2dbeta 코드의 동작과 같다.

| 인자 | 기본값 | 뜻 | 출처 |
|---|---|---|---|
| `--cap_max` | 1,000,000 | surfel 수 상한 | 공통 |
| `--death` | `contrib` | 소멸 판정. `contrib`: 불투명도 ≤ 0.005 **또는** 최근 최대 400회 동안 어느 픽셀에서도 혼합 가중치 < 0.004(`--death_opacity`, `--death_contrib`). `opacity`: 불투명도만(DBS, 2dbeta 동작) | KMT |
| `--sample_by` | `opacity_grad` | 재배치·증식 때 복사할 원본을 뽑는 확률. `opacity_grad`: 불투명도 × (0.05 + 정규화한 화면 공간 위치 기울기, 최대 10 `--grad_clip`). `opacity`: 불투명도만(DBS, 2dbeta 동작) | KMT |
| `--mcmc_order` | `after_step` | `before_step`: 변이 후 옵티마이저 스텝(KMT 동작) | 2dbeta |
| `--sfm_birth_fraction` | 0.1 | 0이면 SfM birth 끔 | 2dbeta |
| `--sfm_observe_interval` | 10 | 100이면 2dbeta_mcmc와 같은 증거 수집 | 통합 |
| `--lobe_init` | `visible` | SB 로브 축의 초기 방향. `visible`: 임의의 학습 카메라에서 그 점으로 가는 방향. `sphere`: θ~U[0,π], φ~U[0,2π](DBS, 2dbeta 동작) | KMT |
| `--kernel` | `beta` | surfel 커널. `beta`: (1−ρ/9)^β, β를 surfel마다 학습. `gauss`: 2DGS의 exp(−ρ/2), 모양 고정(비교용) | KMT (2dbeta는 Beta 전용) |
| `--plane_mask_dir` | `masks` | `<source>` 기준 마스크 폴더(`<image_name>.png`, 0/1 또는 0/255) | 2dbeta |
| `--plane_fixed_normal_path` | (없음) | 평면 JSON(`colmap_world`, `n·X = offset`). 없으면 평면 법선은 시점별 법선 분산의 주축으로 정한다 | 2dbeta |
| `--lambda_plane_prior`, `--lambda_plane_depth` | 0, 0 | 평면 법선·깊이 손실 가중치 | 2dbeta |
| `--plane_prior_start`, `--plane_prior_ramp` | 7000, 2000 | 마스크 손실 램프 | 2dbeta |
| `--stop_grad_mask_consistency` / `--plane_exclude_consistency` | 꺼짐 | 마스크 안 노말 일관성: 렌더 노말 분리 / 제외(둘 중 하나) | 2dbeta |
| `--mask_distort`, `--lambda_mask_distort` | 꺼짐, 0 | 마스크 안·밖 왜곡을 따로 평균. 안쪽 가중치 | 2dbeta |
| `--drop_virtual_points` | 꺼짐 | 거울 뒤 허상 COLMAP 점(학습 시점 관측의 절반 이상이 마스크 안이고 카메라 반대편)을 초기 점과 SfM birth 후보에서 뺌. 마스크·평면 JSON 필요 | 통합 |
| `--test_iterations` | (없음) | 해당 반복에서 테스트 PSNR 기록 | 2dbeta |
| `--lambda_plane_hinge` | 0 | 평면 투과율 hinge 가중치(평면 손실과 같이 램프). relu(A_front − `--plane_hinge_front` 0.4)² + relu(`--plane_hinge_plane` 0.6 − A_plane)². A_front·A_plane = 평면 ∓ `--plane_band_delta`(0.012 × 장면 반경, 수직 거리) 앞까지의 누적 alpha. median 깊이가 0.5를 넘는 지점을 band 안에 두게 한다 | plane |
| `--plane_depth_on` | `surf` | 평면 깊이 손실을 걸 깊이. `surf`: depth_ratio에 따른 surf_depth(원본). `both`: expected와 median 둘 다 | plane |
| `--mask_dist_from`, `--mask_dist_ramp` | −1, 2000 | 0 이상이면 마스크 안 왜곡(`--mask_distort`의 안쪽 항)을 이 반복부터 램프로 켬. −1이면 원본 동작(평면 손실 램프) | plane |
| `--geom_render` | 꺼짐 | 마스크가 있는 시점에서 이미지 손실은 전체 렌더로, 기하 손실(노말 일관성·왜곡·평면 법선·깊이·hinge)은 그 시점이 거울을 통해 보는 primitive(평면 뒤 `--virtual_margin` 0.02 × 반경보다 멀고, 시점의 마스크를 `--virtual_mask_dilate` 4 px 넓힌 안으로 투영되는 것)를 뺀 두 번째 렌더로 계산(backward 두 번). 그 렌더의 마스크 안 alpha가 `--geom_alpha_floor` 0.2 아래면 `--lambda_geom_floor` 1.0 × 제곱 hinge. render.py·extract_mesh.py·plane_eval.py도 깊이·노말은 기하 렌더로 낸다 | plane |

## 파일 구성

| 파일 | 내용 |
|---|---|
| `train.py` | 학습(손실, MCMC, SfM birth, 마스크 손실 연결) |
| `scene/dbs_model.py` | 2D-DBS 모델: 파라미터, SB 색, 초기화, PLY, 재배치·증식·birth·노이즈 |
| `scene/sfm_birth.py` | SfM birth 증거 누적·제안(2dbeta_mcmc), COLMAP 후보 읽기 |
| `utils/mask_losses.py` | 마스크 읽기, 평면 법선·깊이 손실, 노말 일관성, 마스크 분리 왜곡(2dbeta_mcmc) |
| `renderer/` | surfel 렌더(KMT) |
| `arguments/` | 인자 |
| `render.py`, `metrics.py`, `extract_mesh.py`, `model_io.py` | 평가(KMT) |
| `scripts/run.sh` | 세 장면 실행(mask / plain) |
| `scripts/ablation.py` | SfM birth·평면 prior 비교 실험 실행기(GPU 병렬, 선택 규칙 포함) |
| `scripts/export_views.py` | 대표 시점의 렌더, 정답, 마스크, 노말, 깊이·불투명도(`.npy`) 저장 |
| `scripts/build_ext.sh`, `scripts/check_ext.py` | 확장 빌드와 동작 확인 |
| `submodules/` | CUDA 확장 소스: 래스터라이저(`dbs_surfel_rasterization`), simple-knn |
| `output` | 학습 출력. `/mnt/data/2/yeeun/2dbeta_yt`로 가는 심볼릭 링크 |
