# 2D-DBS-plane (2D-DBS 통합본의 복사본 + 평면 정렬 실험 기능)

> 2026-11-04 `/home/ipsl/YeeTae/2D-DBS`를 복사해서 만든 실험용 폴더. 원본은 고치지 않았다(원본 래스터라이저·코드 그대로).
> 추가한 것(모두 기본값은 꺼짐이라 인자를 주지 않으면 원본과 같은 동작):
> - 래스터라이저 평면 band 입력: 픽셀마다 (z_lo, z_hi)를 주면 그 깊이 앞 fragment들의 누적 alpha를 auxiliary map 8·9번 채널로
>   내고 기울기도 흘린다(`submodules/diff-surfel-rasterization`, 이 폴더 안에서 따로 빌드).
> - 평면 투과율 hinge, 평면 깊이 손실을 expected·median 둘 다에, 마스크 안 왜곡 시작 시점, 기하 렌더 분리(`--geom_render`).
> - 평가: `scripts/plane_eval.py`(렌더 깊이가 평면에 얼마나 붙었나), `scripts/check_band.py`(band 기울기 검사).
> 실험 실행기: `/mnt/data/2/yeeun/2dbeta_yt/plane_20261104/scripts/driver.py`.

## 원본(2D-DBS 통합본) 설명


> 2026-11-03 작성. 같은 아이디어(Beta 분포 기반 2D 커널 스플래팅)를 따로 구현한 두 코드를 합쳤다.
> - KMT: `/home/ipsl/mintae/2D-DBS_KMT` (WORK1-B, 마스크 없는 2D-DBS)
> - 2dbeta_mcmc: `/home/ipsl/yeeun/2dbeta_mcmc` (2D-DBS + 마스크 입력 + 마스크 손실)
>
> 이 폴더는 코드만 있다. 학습·실험은 아직 돌리지 않았다(코드 동작 확인용 1,500회 스모크 테스트만 했다).

## 무엇을 어디서 가져왔나

두 코드의 표현은 같다: 2D Beta surfel, 커널 `(1 − ρ/9)^β`(β = 4e^b, 3σ에서 끝남), SH0 + spherical-beta 로브 2개, MCMC 밀집화.
다른 부분에서 더 나은 쪽을 골랐다.

| 부분 | 고른 쪽 | 내용 |
|---|---|---|
| 커널 모양 범위 | KMT | b ∈ [−3, 3] (β ∈ [0.2, 80]). 2dbeta_mcmc는 [−10, 4.6] |
| 로브 초기화 | KMT | `visible`: 각 로브가 임의의 학습 시점 광선을 향한다. DBS식 구 균등 초기화는 절반이 어느 카메라에서도 안 보여 죽은 채 시작한다 |
| 래스터라이저 | KMT + 2dbeta_mcmc | KMT 확장(Beta/Gauss 전환, 커널별 최대 혼합 가중치 `wmax`, 픽셀별 조각 수)에 2dbeta_mcmc의 `surfelSupport`를 넣었다: 저역 필터로 그려지는 조각(픽셀보다 작거나 옆으로 선 surfel)은 surfel 중심 깊이를 쓴다. 원래는 평면을 디스크 밖까지 연장한 교점 깊이를 썼다 |
| 근거리 컷 | KMT | 0.01(장면 단위). 2DGS 기본 0.2는 카메라에 그보다 가까운 얇은 거울 면을 지운다. 빌드 때 정한다(`NEAR_PLANE`) |
| 소멸 판정 | KMT | 불투명도 ≤ 0.005 **또는** 현재와 직전 3개 밀집화 구간(최대 400회)의 최대 혼합 가중치 < 0.004(가려져서 기여가 없는 surfel도 회수) |
| 재배치·증식 원본 샘플링 | KMT | 불투명도 × (0.05 + 정규화한 화면 공간 기울기) — 오차가 큰 곳에 surfel을 보낸다 |
| 변이 시점 | 2dbeta_mcmc | 옵티마이저 스텝 **뒤**에 재배치. 앞에 하면 재배치된 행에 죽은 surfel의 기울기가 적용되고, 증식하는 스텝은 파라미터가 바뀌어 그 스텝 갱신이 통째로 빠진다 |
| Adam 모멘트 | 2dbeta_mcmc | 재배치로 바뀐 행 전부(dead와 원본) 초기화. KMT는 원본만 |
| SGLD 노이즈 | KMT | Σz·(1−o)^100 (3DGS-MCMC·DBS 원식). 2dbeta_mcmc는 Σ 대신 표준편차를 써서 1/scale배 큰 걸음이었다 |
| SfM birth | 2dbeta_mcmc (수정) | 믿을 만한 COLMAP 점(재투영 오차 ≤ 1 px, 3장 이상) 중 학습 잔차가 큰 점을 죽은 행에 새 surfel로 넣는다 |
| 마스크·평면 손실 | 2dbeta_mcmc | 평면 법선, 평면 깊이, 마스크 분리 왜곡, 마스크 안 노말 일관성 처리(유지/분리/제외). 인자 이름도 그대로다 |
| PLY 형식, 평가 | KMT | `render.py`, `metrics.py`(마스크 안·밖 PSNR), `extract_mesh.py`. PLY는 KMT 형식이라 KMT 평가 도구도 읽는다 |

## 뺀 것

- **capacity-neutral boundary split** (`utils/boundary_geometry.py`, `--boundary_split` 이하 인자): 요청대로 넣지 않았다.
- 2dbeta_mcmc의 실험·진단 기능. 마지막 학습 레시피(`run_train.sh`의 활성 명령)에는 하나도 쓰이지 않는다.
  - ADC→MCMC warm-up, G2 allocation policy, MSE fine-tune
  - SB 로브 반구 제약(`--all_contraint`, `--sb_online`, `--sb_candidate_dir`): 래스터라이저의 디버그 추적(trace) 경로가 필요하고, `sb_candidate_dir`는 체크포인트에서 재개하는 사후 실험이다
  - reflection diagnostics, ROI/trace 디버그 버퍼, network GUI, 체크포인트 재개
- KMT의 거울 기하 평가(`eval_geometry.py`, `mesh_metrics.py`, `mirror.py`, `ref_planes/`). 필요하면 KMT 폴더의 도구를 이 출력에 그대로 쓸 수 있다(PLY·`cfg_args` 형식이 같다).

## 두 원본과 동작이 다른 곳 (실험으로 검증하지 않음)

1. **SfM birth 증거 수집 간격**: 2dbeta_mcmc는 밀집화 단계(100회)마다 한 시점만 보고 epoch마다 초기화한다. 점이 태어나려면 같은 epoch의 2개 시점 이상에서 잔차가 있어야 한다.
   - 학습 시점이 121장인 discussion_room에서는 epoch당 1~2번만 보므로 1,500회 스모크 테스트에서 0건이었다. 2dbeta_mcmc의 market 실행에서도 birth는 재배치의 0.24%(4,990건)뿐이었다.
   - 그래서 10회마다 본다(`--sfm_observe_interval 10`). 100을 주면 원래와 같다. 한 번에 태어나는 수의 상한(행 수의 0.01%)은 그대로다.
2. **SfM birth로 태어난 surfel의 로브**: 원래는 로브 색 입력을 −10으로 둬서 softplus 기울기가 사실상 0이었다(로브가 영영 학습되지 않음). 초기화와 같게 바꿨다(색 0.1, `visible` 방향).
3. **birth 슬롯**: 원래는 재배치를 먼저 하고 재배치된 행을 birth로 덮어써서, 원본 surfel의 불투명도만 나뉘고 복사본은 사라졌다. 지금은 birth 슬롯을 먼저 떼어 내고 나머지 dead만 재배치한다. birth 행은 그 단계의 재배치 원본도 되지 않는다.
4. birth의 크기·회전을 가져올 이웃에서 dead 행을 뺐다.
5. `surfelSupport`가 Gauss 커널도 3σ(bbox 경계)에서 자른다. Gauss는 비교용 옵션이라 영향이 작다.

## 학습 방식 요약

학습 방식과 손실 함수는 따로 정리한 설명 페이지에 자세히 있다. 요약은 다음과 같다.

- 매 반복: 학습 시점 하나를 렌더한다.
  - `0.8·L1 + 0.2·(1−SSIM)`
  - (500~25,000회) `0.01·mean(scale)`
  - (7,000회~) `0.05·노말 일관성`
  - 마스크 손실(쓸 때)
- 500~25,000회, 100회마다(옵티마이저 스텝 뒤): 소멸 판정 → SfM birth → 재배치 → 5% 증식(상한 `cap_max`) → SGLD 노이즈.
- 마스크 손실(2dbeta_mcmc 마지막 레시피, `scripts/run.sh`의 `mask` 모드):
  - 평면 법선 0.01과 평면 깊이 0.1. 7,000회부터 2,000회에 걸쳐 0→1로 켠다.
  - 마스크 안 노말 일관성은 렌더 노말을 분리(detach)한다.
  - 마스크 안 왜곡 0.01. 같은 램프를 따른다.

## 설치 (이 PC)

```bash
cd /home/ipsl/YeeTae/2D-DBS
bash scripts/build_ext.sh                  # 제자리 빌드 후 scripts/check_ext.py가 돈다. 마지막 두 줄이 OK면 된다
NEAR_PLANE=0.2 bash scripts/build_ext.sh   # (선택) 2DGS 근거리 컷으로 다시 빌드
```

- Python 환경은 `/home/ipsl/yeeun/2dbeta_mcmc/.conda/envs/2dbeta`(Python 3.8, torch 2.0.0+cu118, CUDA 11.8)다. 다른 환경은 `ENV=<경로>`로 준다.
- 확장은 환경에 설치하지 않는다. `submodules/` 안에 제자리 빌드하고 `cuda_ext.py`가 `sys.path` 앞에 둔다. 패키지 이름이 `dbs_surfel_rasterization`이라 2dbeta 환경의 `diff_surfel_rasterization`과 겹치지 않는다.
- `.cu`를 고치거나 torch가 바뀌면 다시 빌드한다.

## 실행

```bash
cd /home/ipsl/YeeTae/2D-DBS
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh mask      # garden, market, discussion_room: 마스크 + 손실
CUDA_VISIBLE_DEVICES=1 bash scripts/run.sh plain     # 같은 장면, 마스크 없이(기준선)
SCENES="market" bash scripts/run.sh mask 1           # 장면 하나, 시드 1
```

- 출력 폴더 `./output`은 `/mnt/data/2/yeeun/2dbeta_yt`로 가는 심볼릭 링크다. 시스템 디스크(`/`)가 94% 차 있어서다(57 GB 남음).
  - `-m ./output/<이름>`으로 주면 실제로는 `/mnt/data/2/yeeun/2dbeta_yt/<이름>`에 저장된다. `run.sh`의 기본 출력 위치(`OUT`)도 이것이다.
  - 상대 경로라서 이 폴더(`/home/ipsl/YeeTae/2D-DBS`)에서 실행한다.
- 데이터: `/mnt/data/2/yeeun/2dbeta_mcmc/dataset/<장면>` (`DATA=`로 바꿈).
- 장면별 설정(KMT 규약 + 2dbeta_mcmc의 마스크·평면):

| 장면 | 해상도 | `cap_max` | 마스크 | 평면 JSON |
|---|---|---|---|---|
| garden | `-r 4` (1297×840) | 2,175,270 | `masks_reflection` | `reflection_plane_estimate/plane.json` |
| market | `-r 2` | 2,000,000 | `masks_binary` | `market_plane_estimate_pp/plane.json` |
| discussion_room | `-r 2` | 2,000,000 | `masks_binary` | `mirror_plane_estimate/plane.json` |

  - `RES="-r 2"`, `CAP=<N>`로 바꿀 수 있다. 2dbeta_mcmc는 해상도를 주지 않아(폭 1600으로 축소) market 4,779,409, garden 2,767,805, discussion_room 1,500,000을 썼다.
  - 테스트 시점은 8장마다 1장이다. garden의 반사 마스크는 화면의 0.3~1.6%라서 마스크 안 PSNR은 0.2% 이상인 시점만 센다(`--min_cov 0.002`).
- 출력: `<OUT>/<모드>_<장면>_s<시드>/` 아래에 다음 파일이 생긴다.
  - `point_cloud/iteration_30000/point_cloud.ply`
  - `train_stats.jsonl`: 밀집화 단계별 기록
  - `mask_losses.jsonl`: 100회마다 마스크 손실 진단
  - `metrics.json`: PSNR, SSIM, LPIPS, 마스크 안·밖 PSNR
- `MESH=1`이면 TSDF 메시도 만든다(장면당 RAM 20~30 GB).

개별 명령:

```bash
conda activate /home/ipsl/yeeun/2dbeta_mcmc/.conda/envs/2dbeta
D=/mnt/data/2/yeeun/2dbeta_mcmc/dataset/market
cd /home/ipsl/YeeTae/2D-DBS
python train.py -s $D -r 2 -m ./output/market_mask --eval --cap_max 2000000 --data_device cpu \
  --plane_mask_dir masks_binary --plane_fixed_normal_path $D/market_plane_estimate_pp/plane.json \
  --lambda_plane_prior 0.01 --lambda_plane_depth 0.1 --plane_prior_start 7000 --plane_prior_ramp 2000 \
  --stop_grad_mask_consistency --mask_distort --lambda_mask_distort 0.01
python render.py -m ./output/market_mask
python render.py -m ./output/market_mask --skip_train --skip_mesh   # 2DGS 형식: test/ours_<it>/vis/depth_*.tiff, normal_*.png
python metrics.py -m ./output/market_mask --mask masks_binary
python extract_mesh.py -m ./output/market_mask      # garden: --depth_range radius
```

SfM birth·평면 prior 비교 실험(2026-11-03, 결과: `./output/ablation`):

```bash
python scripts/ablation.py --gpus 0 1 2 3       # 장면마다 nosfm, sfm, 둘 중 나은 쪽 + prior. 끝난 단계는 건너뜀
python scripts/ablation.py --runs lounge_sfm lounge_sfm_prior --gpus 0 1   # 지정한 실험만(선택 단계 없음). lounge cap은 KMT p2 값
python scripts/ablation.py --runs discussion_room_sfm_prior_early discussion_room_sfm_prior_early_novirt --gpus 2 3   # prior 1k부터, + 허상 점 제외
python scripts/export_views.py -m ./output/ablation/market_sfm --mask masks_binary   # 대표 시점 렌더/깊이/노말
python scripts/export_views.py -m <run> --views frame_00801 --out <run>/views_extra   # 원하는 시점, 다른 폴더
```

- 실험은 GPU당 하나씩 돌고, 같은 장면의 nosfm·sfm은 동시에 시작한다. 진행 기록은 `status.jsonl`, 로그는 `logs/<실험>.log`에 남는다.
- nosfm·sfm 선택 규칙: 테스트 PSNR이 0.05 dB 이상 높은 쪽, 차이가 그보다 작으면 학습 시간이 짧은 쪽. 결과는 `decision_<장면>.json`에 기록된다.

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
