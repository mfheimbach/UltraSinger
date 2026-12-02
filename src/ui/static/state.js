// What the workbench holds: the plan (GET /api/plan), the run state (GET /api/state), and the bench itself.
export const S = {plan: null, run: {active: null, bars: null, runs: [], results: []}};
export const ui = {base: "", overrides: [], layout: null, sel: null, selGroup: null, placing: null, size: "3", tuneSize: "3", exp: null,
                   groups: new Set(), drawer: false,
                   checkpoints: true, measure: true, steps: null, refSteps: null, showPlaces: false,
                   tab: "measured", editNotes: null, dataflow: false, modulesOpen: false, mmetric: {}};
S.notes = {};
