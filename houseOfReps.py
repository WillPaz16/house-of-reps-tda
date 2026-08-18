## 
# House of Representatives Project
# Will Paz, Lexi Dudones
# 4.5.24

####################################

# Import packages and clean data

import numpy as np
import pandas as pd
from ripser import ripser
from persim import plot_diagrams
from sklearn.decomposition import PCA

def loadData():
    members = (
        pd.read_csv("Hall_members.csv")
        .loc[lambda x: x['chamber'] == "House"]  # Select rows where chamber is "House"
        .loc[:, ["congress", "chamber", "icpsr", "party_code"]]  # Select specific columns
        .drop_duplicates()  # Remove duplicate rows
    )

    votes = (
        pd.read_csv("Hall_votes.csv")
        .loc[:, ["congress", "chamber", "icpsr", "rollnumber", "cast_code"]]  # Select specific columns
    )

    df = pd.merge(votes, members, how='left', on=['congress', 'chamber', 'icpsr'])
    
    return df

####################################

# Create an initial vote matrix

def initializeVoteMatrix(df):
    members = df['icpsr'].unique()
    issues = np.sort(df['rollnumber'].unique())

    voteMatrix = pd.DataFrame(0, index=members, columns=issues)

    unique_rolls = set(issues)

    for _, row in df.iterrows():
        icpsr = row['icpsr']
        rollnumber = row['rollnumber']
        cast_code = row['cast_code']

        if rollnumber in unique_rolls:
            voteMatrix.at[icpsr, rollnumber] = cast_code

    return voteMatrix

####################################
        
# Create the mapping function to create the dissimilarity space

def mapVotes(vote):
        if vote == 1:    # Yea
            return 1
        elif vote == 6:  # Nay
            return -1
        else:            # Other
            return 0

def createVoteMatrix(df):
    # Used ChatGPT to help with this function
    voteMatrix = initializeVoteMatrix(df)

    mapping = {
        1: 1,    # Yea → 1
        6: -1    # Nay → -1
    }

    # Replace 1 → 1, 6 → -1, all others → 0
    voteMatrix = voteMatrix.replace(mapping)
    voteMatrix = voteMatrix.mask(~voteMatrix.isin([-1, 1]), 0)

    return voteMatrix


####################################

# Create the dissimilarity matrix

def createDissimilarityMatrix(voteMatrix, members):
    dissimilarityMatrix = pd.DataFrame(0.0, index=members, columns=members)

    for member1 in members:
        for member2 in members:
            diff = np.abs(voteMatrix.loc[member1] - voteMatrix.loc[member2])
            dissimilarity = diff.sum()
            dissimilarityMatrix.at[member1, member2] = dissimilarity
    
    dissimilarityMatrix = np.array(dissimilarityMatrix)
    voteMatrix = np.array(voteMatrix)
    return dissimilarityMatrix, voteMatrix

####################################

# Calculate dissimilarity between two events of the event list

def calculateDissimilarity(M, set1, set2, clusterType):
    """
    Calculates dissimilarity between two events of the event list

    Args:
        M (np.array): Dissimilarity matrix
        set1 (set): _description_
        set2 (set): _description_

    Raises:
        ValueError: _description_

    Returns:
        int: type of dissimilarity between two events
    """
    if clusterType == 'min':
        # Minimum dissimilarity between any two points in the sets
        return min(M[i, j] for i in set1 for j in set2)
    elif clusterType == 'ave':
        # Average dissimilarity between all pairs of points in the sets
        total = sum(M[i, j] for i in set1 for j in set2)
        return total / (len(set1) * len(set2))
    elif clusterType == 'max':
        # Maximum dissimilarity between any two points in the sets
        return max(M[i, j] for i in set1 for j in set2)
    else:
        raise ValueError("Unknown linkage type: choose 'min', 'ave', or 'max'.")
    
####################################

# Perform clustering on the dissimilarity matrix

def cluster(M, clusterType):
    """
    Apply clustering algorithms learned in class.

    Args:
        M (np.array): a dissimilarity matrix
        clusterType (String): "min", "ave", or "max"

    Returns:
        list of (threshold, list of clusters) pairs
    """
    n = len(M)
    eventList = []
    
    for i in range(n):
        for j in range(i+1, n):
            eventList.append(M[i, j])

    eventList = sorted(set(eventList))

    singletons = [{i} for i in range(n)]
    history = []

    for threshold in eventList:
        # Find the pair of sets that can be merged
        mergeCandidates = []

        for i in range(len(singletons)):
            for j in range(i + 1, len(singletons)):
                dissimilarity = calculateDissimilarity(M, singletons[i], singletons[j], clusterType)
                if dissimilarity <= threshold:
                    mergeCandidates.append((i, j, dissimilarity))

        if mergeCandidates:
            mergeCandidates.sort(key=lambda x: x[2])

            set1_index, set2_index, dist = mergeCandidates[0]
            new_set = singletons[set1_index].union(singletons[set2_index])

            # Remove the two sets being merged
            singletons = [s for k, s in enumerate(singletons) if k != set1_index and k != set2_index]
            singletons.append(new_set)

            # Save the FULL list of clusters after this merge
            current_clusters = [sorted(list(s)) for s in singletons]
            history.append((threshold, current_clusters))

    return history

####################################

# Run clustering on the dissimilarity matrix

def runClustering(M):
    clusterType = input("Enter clustering type (min, ave, max): ").strip().lower()
    clusters = cluster(M, clusterType)
    print("\nClustering Complete.")
    return clusters

####################################

from random import sample

def generateRandomSubset(memberList, fullDataFrame, subsetSize=50):              
    n = len(memberList)
    if subsetSize > n:
        raise ValueError("Subset size cannot be larger than the number of members.")

    # Randomly sample unique indices
    randomIndices = sorted(sample(range(n), subsetSize))
    subMembers = memberList[randomIndices] if isinstance(memberList, np.ndarray) else [memberList[i] for i in randomIndices]

    # Filter the dataframe to include only rows for the selected members
    filteredDataFrame = fullDataFrame[fullDataFrame['icpsr'].isin(subMembers)]

    # Create vote matrix for the filtered data
    voteMatrix = createVoteMatrix(filteredDataFrame)
    filteredMembers = filteredDataFrame['icpsr'].unique()

    return randomIndices, filteredDataFrame, filteredMembers, voteMatrix

#############################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def PCA(partyICPSR, voteMatrix):
    '''Improved 2D PCA projection of voteMatrix with party colors.'''

    # Load party codes
    party = partyICPSR['party_code'].to_numpy()
    
    # Transpose: reps as columns, votes as rows
    voteMatrixTrans = voteMatrix.T

    # Compute covariance matrix
    cov_matrix = np.cov(voteMatrixTrans)

    # Eigen decomposition
    e_val, e_vec = np.linalg.eigh(cov_matrix)

    # Sort eigenvalues/eigenvectors in descending order
    idx = np.argsort(e_val)[::-1]
    e_vec = e_vec[:, idx]

    # Select top 2 components
    W = e_vec[:, :2]

    # Project data
    pca_matrix = W.T @ voteMatrixTrans  # shape (2, num_reps)

    # Used ChatGPT to help with this function
    # Build masks for each party
    democrat_mask = party == 100
    republican_mask = party == 200
    other_mask = ~(democrat_mask | republican_mask)

    # Plot each party
    plt.scatter(pca_matrix[0, democrat_mask], pca_matrix[1, democrat_mask], color='blue', label='Democrat')
    plt.scatter(pca_matrix[0, republican_mask], pca_matrix[1, republican_mask], color='red', label='Republican')
    plt.scatter(pca_matrix[0, other_mask], pca_matrix[1, other_mask], color='purple', label='Other')


    plt.title('2D PCA Projection of Voting Data')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.show()

####################################

# Menu for further options

def menu(df, dissimilarityMatrix, partyICPSR, voteMatrix, randSubset):
    from ripser import ripser
    from persim import plot_diagrams
    from persim import PersLandscapeExact
    from persim.landscapes import plot_landscape_simple
    from pylab import show
    import numpy as np

    while True:
        print("\nHere are the available further options:")
        print("1. Perform linkage clustering")
        print("2. Perform PCA (only works when you choose congressional votes)")
        print("3. Plot persistence diagram")
        print("4. Plot persistence landscape")
        print("5. Exit (Need to rerun the program to use a different Congress or subset)")

        choice = input("Please enter your choice (1/2/3/4/5): ").strip()

        if choice == '1':
            clusters = runClustering(dissimilarityMatrix)
            if clusters:
                for threshold, current_clusters in clusters:
                    clusters_str = ", ".join(str(set(cluster)) for cluster in current_clusters)
                    print(f"Clusters at parameter value R = {threshold}: {clusters_str}")
            else:
                print("No clusters returned.")
        
        elif choice == '2':
            if randSubset is None:
                print("PCA requires congressional votes. Please rerun the program and select 'congressional votes'.")
            else:
                print("Performing PCA...")
                PCA(partyICPSR, voteMatrix)
                print("PCA complete.")

        elif choice == '3':
            print("Generating persistence diagram...")
            data = ripser(dissimilarityMatrix, maxdim=1, distance_matrix=True)['dgms']
            plot_diagrams(data, show=True)

        elif choice == '4':
            print("Generating persistence landscape...")
            dissimilarityMatrix = np.array(dissimilarityMatrix)
            data = ripser(dissimilarityMatrix, maxdim=1, distance_matrix=True)
            dgms = data.get('dgms')
            ple = PersLandscapeExact(dgms=dgms, hom_deg=1)
            ax = plot_landscape_simple(ple)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles=handles[:5])
            show()

        elif choice == '5':
            print("Exiting the program.")
            return

        else:
            print("Invalid choice. Please try again.")


####################################

# Create the main function to run the program
def main():
    print("Welcome to the House of Representatives Project!")
    
    initializer = input("Is your data in the same directory as this script? (y/n): ")
    if initializer.lower() == 'y':
        try:
            print("Loading data...")
            df = loadData()
            print("Data loaded successfully.")
        
        except FileNotFoundError:
            print("Data files not found. Please ensure 'Hall_members.csv' and 'Hall_votes.csv' are in the same directory as this script.")
            return
    else:
        print("Please move the data files to the correct directory and try again.")
        return
        
    congress = input("Which Congress would you like to look at? (e.g. 119): ")
    try:
        congress = int(congress)
        if congress < 1:
            raise ValueError("Congress number must be a positive integer.")
        elif congress > 119:
            raise ValueError("Congress number must be less than or equal to 119.")
    except ValueError:
        print("Invalid input. Please enter a valid Congress number.")
        return
    
    # Filter the data for the selected Congress
    print(f"You have selected Congress {congress}.")
    df = df[df['congress'] == congress]
    if df.empty:
        print(f"No data found for Congress {congress}.")
        return
    
    members = df['icpsr'].unique()
    voteMatrix = createVoteMatrix(df) 
                  
    choice = input("Would you like to use the issues or congressional votes as the basis for the dissimilarity matrix? (i/c): ")
    if choice.lower() == 'i':
        voteMatrix = voteMatrix.T
        members = df['rollnumber'].unique()
        print("Transposing the vote matrix to use issues as the basis.")
    
    print("Creating the dissimilarity matrix...")
    dissimilarityMatrix, voteMatrix = createDissimilarityMatrix(voteMatrix, members)
    
    choice = input("Would you like to see the dissimilarity matrix? (y/n): ")
    if choice.lower() == 'y':
        print(dissimilarityMatrix)
        
    randSubset = None
        
    choice = input("Would you like to generate a random subset of members? (y/n): ")
    if choice.lower() == 'y':
        size = int(input("Enter the size of the random subset (e.g. 50): "))
        randSubset, df, members, voteMatrix = generateRandomSubset(members, df, size)
        print("Random subset generated.")

        print("Recomputing dissimilarity matrix for the random subset...")
        dissimilarityMatrix, voteMatrix = createDissimilarityMatrix(voteMatrix, members)
        
    partyICPSR = (
        df[['icpsr', 'party_code']]
        .drop_duplicates(subset='icpsr')
        .set_index('icpsr')
    )
        
    menu(df, dissimilarityMatrix, partyICPSR, voteMatrix, randSubset)
            
main()




