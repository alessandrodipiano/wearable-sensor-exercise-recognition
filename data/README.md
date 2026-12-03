# Local research data

Participant data is not included in this repository and is not publicly
distributed. Place an authorized local copy under `data/raw/` using this
structure:

```text
data/raw/
  s1/ ... s5/
    e1/ ... e8/
      template_times.txt
      u1/ ... u5/
        test.txt
        template_session.txt
```

The original `notebooks/preprocessing.ipynb` reads the `test.txt` recordings,
merges sensor channels, labels activity intervals, and writes
`data/processed_data.csv`. Run it with `notebooks/` as the working directory to
preserve the notebook's relative paths and recorded idle-boundary handling.

The training feature builder also requires a local `data/subject_info.csv` with
columns `subject,gender,age,weight,height` and one row per subject ID present in
the raw directory. Start from `subject_info.example.csv` and fill it using your
authorized local study data. Raw files, processed data, and participant profiles
are ignored by Git.
