#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# RoboLab-120 closed-loop evaluation of the latent policy against a running policy server
# (scripts/serve_policy.sh). Run it in the RoboLab environment, for one task or for all 120:
#
#   ROBOLAB_DIR=/path/to/RoboLab bash scripts/eval_robolab.sh AnimalsInBinTask
#   ROBOLAB_DIR=/path/to/RoboLab bash scripts/eval_robolab.sh all
#
# Each task runs NUM_ENVS parallel episodes with the default instructions and RoboLab's subtask
# progress checking (the partial credit of the RoboLab score), and writes
# $ROBOLAB_DIR/output/${RUN_NAME}_${INSTR_TYPE}_s<k>/episode_results.jsonl (k = the task's index
# below). `all` runs the tasks one after another, then scores the run with
# robolab_eval/score_robolab.py.
#
# Required environment:
#   ROBOLAB_DIR   the RoboLab checkout
#
# Optional environment:
#   RUN_NAME (laxe_eval), NUM_ENVS (10), INSTR_TYPE (default), POLICY_HOST (127.0.0.1),
#   POLICY_PORT (8001), SIM_DEVICE (Isaac Sim --device, for example cuda:1)
#
# ROBOLAB_DIR may be relative to the directory the script is run from.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath ROBOLAB_DIR
: "${ROBOLAB_DIR:?set ROBOLAB_DIR to the RoboLab checkout}"
RUN_NAME="${RUN_NAME:-laxe_eval}"
NUM_ENVS="${NUM_ENVS:-10}"
INSTR_TYPE="${INSTR_TYPE:-default}"

TASKS=(
  AnimalsInBinTask AppleAndYogurtInBowlTask BBQSauceInBinTask BagelsOnPlateTask BananaInBowlTask
  BananaOnPlateTask BananaThenRubiksCubeTask BananasInBinOneMoreTask BananasInBinThreeTotalTask
  BananasInCrateTask BananasOutOfBinTask BigPumpkinInBinTask BlackItemsInBinTask
  BlockStackingOrderAgnosticTask BlockStackingSpecifiedOrderTask BlocksInBinTask BowlInBinTask
  BowlStackingLeftOnRightTask BowlStackingRightOnLeftTask ButterAboveRaisinTask CannedFoodInBinTask
  ClampInRightBinTask CleanUpToysTask ClearOrganicObjectsTask ClutterPlasticTask ClutterPumpkinTask
  CoffeePotInBinTask CondimentsInBinTask CookingClearPlateTask CookingPickPastaToolTask
  CubesAndBlocksInBinTask DishesInBinTask ElectronicsInBinTask FoodPacking1BoxesTask
  FoodPacking1CansTask FoodPacking2BoxesTask FoodPacking2CansTask FoodPacking3BoxesTask
  FoodPacking3CansTask FoodPackingByColorTask FruitsGreenLimesOnPlateTask
  FruitsMovingOrangeOrLimeTask FruitsMovingTask FruitsOnPlate3Task FruitsOnPlateTask FruitsOnionTask
  FruitsOnionToPlateTask FruitsOrangesOnPlateTask GrabABagelTask GrabAFruitTask GreenSpoonsInPotTask
  HammersInLeftBinTask JugsOnShelfTask KeyboardOutOfBinTask LargerObjectRaisinBoxInBinTask
  MarkerInMugTask MouseOnKeyboardTask MoveBananaToBagelPlateTask MustardAboveRaisinTask
  MustardInLeftBinTask MustardInRightBinTask NonHammerToolsInRightBinTask OneBottleInSquarePailTask
  OneBottleOnShelfTask PhoneOrRemoteInBinTask PickDrillTask PickGlassesTask PickOrangeObjectTask
  PickUpBluePitcherTask PickUpGreenObjectTask PinkSpoonInPotTask PlasticBottlesInSquarePailTask
  PutBowlOnShelfTopTask PutMugsOnShelfTask PutTwoMugsOnShelfTask RecycleCartonTask
  RecycleCartonsOnBoxTask RecycleCartonsVerticalCrateTask RedDishesInBinTask RedItemsInBinTask
  ReorientAllMugsTask ReorientJugTask ReorientRedMugTask ReorientWhiteMugsTask
  RubiksCubeAndBananaTask RubiksCubeBehindBowlTask RubiksCubeInFrontOfBowlTask
  RubiksCubeLeftOfBowlTask RubiksCubeOrBananaTask RubiksCubeRightOfBowlTask RubiksCubeTask
  RubiksCubeThenBananaTask RubiksCubesInBinTask SauceBottlesCrateTask SmallPumpkinInBinTask
  SmallerObjectButterInBinTask SmartphoneInBinTask SpoonInMugTask SpoonsInPotTask
  Stack3RubiksCubeTask StackWhiteMugsTask StackYellowOnRedTask TakeMeasuringSpoonOutTask
  TakeMugsOffOfShelfTask TakeSpatulaOffShelfTask ThrowAwayAppleTask ThrowAwaySnacksTask
  ToolOrganizationBothTask ToolOrganizationTask ToolsPickingAllHammersTask ToolsPickingDrillTask
  ToolsPickingHammerTask ToyInBinTask UnstackRubiksCubeTask UtensilsInMugTask
  WhiteMugInCenterOfTableTask WhiteMugsInBinTask WoodSpatulaToBowlTask YellowAndWhiteObjectsInBinTask
  YogurtInBowlTask
)

run_task() {
  local task="$1" idx="" i
  for i in "${!TASKS[@]}"; do [ "${TASKS[$i]}" = "$task" ] && idx="$i"; done
  [ -n "$idx" ] || { echo "unknown task $task" >&2; return 1; }
  local sim_args=()
  [ -n "${SIM_DEVICE:-}" ] && sim_args=(--device "$SIM_DEVICE")
  (
    cd "$ROBOLAB_DIR"
    PYTHONPATH="$ROOT/robolab_eval:$ROBOLAB_DIR${PYTHONPATH:+:$PYTHONPATH}" \
      python -m laxe_robolab_client.run \
      --policy-host "${POLICY_HOST:-127.0.0.1}" --policy-port "${POLICY_PORT:-8001}" \
      --task "$task" --num-envs "$NUM_ENVS" --headless --instruction-type "$INSTR_TYPE" --enable-subtask \
      --output-folder-name "${RUN_NAME}_${INSTR_TYPE}_s${idx}" ${sim_args[@]+"${sim_args[@]}"}
  )
}

if [ "${1:-}" = "all" ]; then
  for task in "${TASKS[@]}"; do run_task "$task"; done
  python "$ROOT/robolab_eval/score_robolab.py" "$ROBOLAB_DIR/output/${RUN_NAME}_${INSTR_TYPE}"_s*
else
  run_task "${1:?usage: eval_robolab.sh <TaskName>|all}"
fi
