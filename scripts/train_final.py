from phatcl_pipeline import *
if __name__ == '__main__':
    a = make_parser('PhaTCL final training').parse_args()
    device, Model, out_dir = setup(a)
    summary = json.loads((out_dir / 'cv_summary.json').read_text())
    for key, expected in summary.get('hyperparameters', {}).items():
        if getattr(a, key) != expected:
            raise ValueError(f'CV/final parameter mismatch: {key}: CV={expected}, final={getattr(a,key)}')
    epochs = get_target_epochs(out_dir)
    ref = load_reference(a, device)
    run_final(a, ref, device, Model, out_dir, epochs)
