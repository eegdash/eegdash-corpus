import numpy as np


def test_preprocess_falls_back_to_names_when_no_channel_is_typed_eeg():
    """channels.tsv with type n/a makes EEGDash mark everything misc (ds005697): the bank decides instead."""
    import mne

    from eegdash_to_reve import Bank, Prepared, preprocess_recording

    bank = Bank(["Cz", "Pz", "Fz"], np.eye(3))

    rng = np.random.default_rng(0)
    info = mne.create_info(["Cz", "Pz", "Fz", "ECG"], 250.0, ["misc"] * 4)
    raw = mne.io.RawArray(rng.normal(0, 20e-6, (4, 250 * 60)), info, verbose="ERROR")
    res = preprocess_recording(raw, bank)
    assert isinstance(res, Prepared) and res.typed_from_names
    assert res.names == ["Cz", "Fz", "Pz"] and res.dropped == ["ECG"] and res.data.shape == (200 * 60, 3)
