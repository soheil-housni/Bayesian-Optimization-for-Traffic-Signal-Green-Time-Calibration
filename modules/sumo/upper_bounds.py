import sympy as sp


def get_upper_bounds(initial_tl_df,df_gt):
    
    initial_tl_df=initial_tl_df.sort_values(by=["tl","state"])
    initial_tl_df_to_change=initial_tl_df.loc[initial_tl_df["to_change"]==1]

    def finding_upper_bound(tl_cumulative_constant_duration):
        x = sp.symbols('x', integer=True, positive=True)
        equation=sp.Eq(90-x-tl_cumulative_constant_duration,1)
        solution = sp.solve(equation, x)
        return solution[0]

    def filter_lower_bounds(row,df_gt):
        tl=row["tl"]
        lower_bound=row["lower_bound"]
        initial_duration=row["initial_duration"]
        tl_evaluated_list=df_gt["tl"].unique()
        if tl not in tl_evaluated_list:
            return initial_duration
        else:
            return lower_bound

    def filter_upper_bounds(row,df_gt):
        tl=row["tl"]
        upper_bound=row["upper_bound"]
        initial_duration=row["initial_duration"]
        tl_evaluated_list=df_gt["tl"].unique()
        if tl not in tl_evaluated_list:
            return initial_duration
        else:
            return upper_bound

    
    initial_tl_df_to_change["lower_bound"]=5
    initial_tl_df_to_change["lower_bound"]=initial_tl_df_to_change.apply(filter_lower_bounds,args=(df_gt,),axis=1)

    initial_tl_df_to_change["upper_bound"]=initial_tl_df_to_change["tl_cumulative_constant_duration"].apply(finding_upper_bound)
    initial_tl_df_to_change["upper_bound"]=initial_tl_df_to_change.apply(filter_upper_bounds,args=(df_gt,),axis=1)

    lower_bounds=list(initial_tl_df_to_change["lower_bound"].values)
    upper_bounds=list(initial_tl_df_to_change["upper_bound"].values)


    return lower_bounds,upper_bounds