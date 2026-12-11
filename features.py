import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Columns that duplicate another stat (correlation >= 0.999 in the data) are left out:
# receiving_yards, yptarget, rec_adot, ayptarget, rec_td_pct, rush_snaps_pct, offense_td,
# defense_td, total_def_points, extra_point, field_goal, two_point_conversion.
stat_cols = [
    'shotgun', 'no_huddle', 'qb_dropback', 'qb_scramble', 'pass_attempts',
    'complete_pass', 'incomplete_pass', 'passing_yards',
    'yards_after_catch', 'rush_attempts', 'rushing_yards', 'tackled_for_loss',
    'first_down_pass', 'first_down_rush', 'third_down_converted', 'third_down_failed',
    'fourth_down_converted', 'fourth_down_failed', 'rush_touchdown', 'pass_touchdown',
    'safety', 'interception', 'air_yards', 'team_offense_yards', 'team_offense_snaps',
    'pass_snaps_pct', 'offense_td_points', 'defense_td_points',
    'extra_point_points', 'field_goal_points', 'two_point_conv_points',
    'total_off_points', 'yps', 'pass_adot', 'comp_pct',
    'int_pct', 'pass_td_pct', 'ypa', 'ypr',
    'rush_td_pct', 'ypc', 'touches', 'total_tds', 'td_pct', 'total_yards', 'yptouch',
]


def create_initial_offensive_df(csv_fil):
    '''
    The very first game of a season has no previous row, so its diff equals the raw cumulative value, which is still correct there (0 -> 1 on a win).
    Calculate whether each game resulted in a win (see if the team’s win total went up after that game)
    Drop the small number of tie games (26 out of 7326)
    '''
    df = pd.read_csv(csv_fil)
    df = df[df['season_type'] == 'REG']
    df = df.sort_values(['team', 'season', 'week']).reset_index(drop=True)
    grp = df.groupby(['team', 'season'])
    win_diff = df['wins'] - grp['wins'].shift(1).fillna(0)
    tie_diff = df['ties'] - grp['ties'].shift(1).fillna(0)
    df['won'] = win_diff.astype(int)
    df = df[tie_diff == 0].copy()
    return df


def offensive_stats_feature_engineering(df):
    '''
    Raw per-game box score stats, these are the columns the last-3-week rolling averages will get built from.
    The file's own avg_/prev_4_avg_/trend_/z_score_/rel_to_avg_/cum_ columns, when double checked, fold the current week's own game into the window causing leakage.
    The shift(1) drops the current game before the window is built, so this is purely pre-game information: the mean of up to the previous 3 games played.
    '''
    grp = df.groupby(['team', 'season'])
    feature_cols = []
    for col in stat_cols:
        feat_name = f'last3_{col}'
        df[feat_name] = grp[col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        feature_cols.append(feat_name)

    # Record and recent form entering the game, also lagged so they exclude this game.
    df['last3_win_rate'] = grp['won'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df['entering_win_pct'] = grp['win_pct'].transform(lambda s: s.shift(1))
    feature_cols += ['last3_win_rate', 'entering_win_pct']

    # Teams' first game of a season have no prior games to average, so drop them.
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    return df, feature_cols


def plot_top_feature_importances(importances, top_n=20, figsize=(9, 8), colormap='viridis'):
    """
    Plot the top N feature importances as a horizontal bar chart.
    """
    top_importances = importances.head(top_n).sort_values()
    
    fig, ax = plt.subplots(figsize=figsize)
    colors = sns.color_palette(colormap, n_colors=top_n)
    bars = ax.barh(top_importances.index, top_importances.values, color=colors)
    
    for bar, value in zip(bars, top_importances.values):
        ax.text(value + importances.max() * 0.01, bar.get_y() + bar.get_height() / 2, f'{value:.3f}', va='center', fontsize=9)
    
    ax.set_xlim(0, importances.max() * 1.15)
    ax.set_xlabel('Importance')
    ax.set_title(f'Top {top_n} Feature Importances – Win Prediction Model')
    sns.despine(left=True, bottom=True)
    plt.tight_layout()
    plt.show()

