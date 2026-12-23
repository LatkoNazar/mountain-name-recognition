import sys, torch
from evaluate_homonym import predict_cases, cases
from evaluate_voice import run, probe, challenge
from evaluate_cues import run as cue_run

if __name__ == "__main__":
    torch.set_num_threads(4)
    v, s = sys.argv[1], int(sys.argv[2])
    run(v, s)
    predict_cases(v, s, cases())
    cue_run(v, s)
    probe(v, s)
    challenge(v, s)
