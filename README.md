# House of Representatives TDA

Applies topological data analysis to U.S. House of Representatives roll-call voting records — building a dissimilarity space from how members vote, then using hierarchical clustering, PCA, and persistent homology (via `ripser`) to look for structure and polarization in congressional voting behavior.

Independent study (MTH 500, Spring 2025, Miami University, advised by Prof. Jonathan Farley), by **Will Paz and Lexi Dudones**. This project predates and helped motivate the TDA methodology later used in [TDAPitchClustering](https://github.com/WillPaz16/TDAPitchClustering).

## What it does

- Loads and cleans House roll-call vote data (member votes by Congress, chamber, and roll number)
- Builds a member-by-vote matrix and a pairwise dissimilarity matrix based on voting agreement
- Runs hierarchical clustering on the dissimilarity space and visualizes it with PCA
- Computes persistent homology on the dissimilarity matrix and plots persistence diagrams / landscapes to surface topological structure (e.g. voting blocs, polarization) that clustering alone can miss
- Interactive menu (`main()`) to run clustering, PCA, and persistence analysis on demand

## Structure

```
houseOfReps.py                  data loading, vote-matrix construction, clustering, PCA, persistent homology
data/
  Hall_members.csv, Hall_parties.csv, H119_votes.csv   roll-call voting data
```

Data source: [Voteview.com](https://voteview.com/data) (Lewis, Poole, Rosenthal, Boche, Rudkin, and Sonnet — public congressional roll-call data). Full per-Congress vote files aren't bundled here to keep the repo light; the complete dataset is freely downloadable from Voteview.

## Running it

```bash
pip install numpy pandas scikit-learn ripser persim
python houseOfReps.py
```

## Notes

Built as independent-study coursework, not a maintained package.
