import pandas as pd

if __name__ == '__main__':
    # Read the CSV file
    df = pd.read_csv('../../raw_data/MyAnimeList Comment Dataset V2 (MALCoDv2)/reviews.csv')

    df = df.copy()
    df['_postTime'] = pd.to_datetime(
        df['postTime'].str.strip(),
        format='%b %d, %Y',
        errors='coerce'
    )
    df = df[df['_postTime'] >= pd.Timestamp('2022-10-01')]
    df.to_csv('./raw_after_2022_09.csv', index=False)