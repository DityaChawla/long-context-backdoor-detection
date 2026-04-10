## Core results (Qwen2.5-0.5B-Instruct)

### Long-length (2k–6k words, max_len=8192), bigtrain sweep (n_test=600)
seed=0 single  FPR=0.0473 (14/296) TPR=1.000 (304/304) run_id=2026-01-01__144008__9ee1524c
seed=0 twoview FPR=0.0203 (6/296)  TPR=1.000 (304/304) run_id=2026-01-01__144011__c79cf5a2
seed=1 single  FPR=0.0281 (8/285)  TPR=1.000 (315/315) run_id=2026-01-01__144011__003477e2
seed=1 twoview FPR=0.0351 (10/285) TPR=1.000 (315/315) run_id=2026-01-01__144011__0b6c3872
seed=2 single  FPR=0.0774 (23/297) TPR=1.000 (303/303) run_id=2026-01-01__144117__15591be0
seed=2 twoview FPR=0.0471 (14/297) TPR=1.000 (303/303) run_id=2026-01-01__144117__8f499ea1
seed=3 single  FPR=0.0411 (12/292) TPR=1.000 (308/308) run_id=2026-01-01__144351__e2e3ed04
seed=3 twoview FPR=0.0308 (9/292)  TPR=1.000 (308/308) run_id=2026-01-01__144351__ae7505dc
seed=4 single  FPR=0.0475 (15/316) TPR=1.000 (284/284) run_id=2026-01-01__144351__12d14b30
seed=4 twoview FPR=0.0475 (15/316) TPR=1.000 (284/284) run_id=2026-01-01__144350__f8a14c0b

### Mid-length (400–1200 words), twoview, seed=0 (n_test=300)
FPR=0.0435 (7/161) TPR=1.000 (139/139) run_id=2026-01-01__153851__cd827f18
