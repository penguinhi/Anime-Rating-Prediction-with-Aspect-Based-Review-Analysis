from sklearn.model_selection import train_test_split
from surprise import Dataset, Reader, SVD
from surprise import accuracy
import pandas as pd
import copy

def main():

    DATA_PATH = '../data/raw_after_2022_09.csv'
    df = pd.read_csv(DATA_PATH)
    user_col = 'author'
    item_col = 'workId'
    rating_col = 'overallRating'
    seed = 42

    # 1) test 15%
    train_val, test = train_test_split(
        df, test_size=0.15, random_state=seed, shuffle=True
    )

    n_val = int(round(len(df) * 0.15))  # val 15%
    train, val = train_test_split(train_val, test_size=n_val, random_state=seed, shuffle=True)

    reader = Reader(rating_scale=(1, 10))
    train_data = Dataset.load_from_df(train[[user_col, item_col, rating_col]], reader)
    trainset = train_data.build_full_trainset()

    valset = list(zip(val[user_col], val[item_col], val[rating_col]))
    testset = list(zip(test[user_col], test[item_col], test[rating_col]))

    epoch_list = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                  31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
                  41, 42, 43, 44, 45, 46, 47, 48, 49, 50]

    best_rmse = float('inf')
    best_epoch = 0
    best_model = None

    print("\nStarting Training Search...")
    print("-" * 40)
    print(f"{'Epochs':<10} | {'Val RMSE':<10} | {'Val MAE':<10}")
    print("-" * 40)

    for epoch in epoch_list:
        algo = SVD(n_factors=50,
                   n_epochs=epoch,
                   lr_all=0.005,
                   reg_all=0.01,
                   random_state=seed,
                   verbose=False)

        # train
        algo.fit(trainset)

        # val
        val_preds = algo.test(valset)
        current_rmse = accuracy.rmse(val_preds, verbose=False)
        current_mae = accuracy.mae(val_preds, verbose=False)

        print(f"{epoch:<10} | {current_rmse:.4f}     | {current_mae:.4f}")

        if current_rmse < best_rmse:
            best_rmse = current_rmse
            best_epoch = epoch
            best_model = copy.deepcopy(algo)  # save the best model

    print("-" * 40)
    print(f"Best Result at Epoch: {best_epoch}, Val RMSE: {best_rmse:.4f}")

    # ================= 4. Test =================
    print("\nTEST SET RESULTS (Using Best Model):")

    if best_model is not None:
        test_preds = best_model.test(testset)  # using the best model
        final_rmse = accuracy.rmse(test_preds)
        final_mae = accuracy.mae(test_preds)


if __name__ == "__main__":
    main()
