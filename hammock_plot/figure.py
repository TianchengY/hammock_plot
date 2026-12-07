# figure.py
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
from hammock_plot.shapes import Rectangle, Parallelogram, FigureBase
from hammock_plot.unibar import Unibar
import pandas as pd
from hammock_plot.utils import Defaults
import numpy as np
from collections import defaultdict

class Figure:
    """
        Initializes a Figure.
        Parameters:
        df:
        - is computed to have a "color_index" column
        - either has missing variables labeled as missing_placeholder or missing values are dropped
        var_list: the variable list
        value_order:
        - dictionary that contains the order that variables are listed
        - is populated with each variable
        colors:
        -  is a List: [default color] + highlight colors
        same_scale_type:
        - determines if same_scale is for numerical or categorical data
        var_types:
        - Dict of the types of each variable. Either: np.str_, np.floating, or np.integer

        numerical_var_levels, display_type, missing, missing_placeholder, label, unibar, hi_box, width, height, uni_vfill, connector_fraction, min_bar_height_unibar, min_bar_height_connectors, uni_hfill, label_options, display_names, name_options, shape_type, same_scale, violin_bw_method: refer to README file
    """
    def __init__(self,
                # general
                df: pd.DataFrame,
                var_list: List[str],
                weights: str,
                value_order: Dict[str, List[str]],
                numerical_var_levels:  Dict[str, int],
                display_type,#: Dict[str, str],
                missing: bool,
                missing_placeholder: str,
                label: bool,
                unibar: bool,

                # highlighting
                hi_box: str,
                colors: List[str],

                # Layout
                width: float,
                height: float,
                uni_vfill: float,
                connector_fraction: float,
                min_bar_height_unibar: float,
                min_bar_height_connectors: float,
                uni_hfill: float,

                # Other
                label_options: dict,
                display_names: dict,
                name_options: dict,
                shape_type,
                same_scale,
                same_scale_type,
                var_types,
                violin_bw_method
                ):

        self.var_list = var_list
        self.value_order = value_order
        self.same_scale = set(same_scale or [])
        self.missing = missing
        self.missing_placeholder = missing_placeholder
        self.label = label
        self.unibar = unibar
        self.weights = weights

        self.hi_box = hi_box
        self.colors = colors # is a List: [default color] + highlight colors
        
        self.data_df = df

        self.width = width # width of the entire plot
        self.height = height # height of the entire plot
        self.uni_vfill = uni_vfill
        self.connector_fraction = connector_fraction
        self.min_bar_height_unibar = min_bar_height_unibar
        self.min_bar_height_connectors = min_bar_height_connectors
        self.uni_hfill = uni_hfill
        
        self.label_options = label_options
        self.display_names = display_names or {}
        self.name_options = name_options or {}
        self.fig_painter: FigureBase = Rectangle() if shape_type == "rectangle" else Parallelogram()
        self.shape = shape_type

        self.scale = Defaults.SCALE
        self.xmargin = Defaults.XMARGIN
        self.ymargin = Defaults.YMARGIN
        self.bar_unit = Defaults.BAR_UNIT

        # slight gap that should be in between unibars and multivariate connectors
        self.gap_btwn_uni_multi = Defaults.GAP_BTWN_UNI_MULTI if unibar or label else 0
        
        # build and layout unibars
        self.unibars: List[Unibar] = []

        # initialize the unibars
        self.build_unibars(var_types=var_types,
                           display_type=display_type,
                           numerical_var_levels=numerical_var_levels,
                           violin_bw_method=violin_bw_method)

        # layout the unibars
        self.layout_unibars(same_scale, same_scale_type)
    
    """
        adds a unibar to the list of unibars maintained in a Figure
    """
    def add_unibar(self, unibar: Unibar):
        self.unibars.append(unibar)
    
    """
        initializes unibars with data
    """
    def build_unibars(self, var_types, display_type, numerical_var_levels, violin_bw_method):
        # Build unibars
        for i, v in enumerate(self.var_list):
            dtype = var_types[v]
            order = self.value_order[v]
            label_opts = self.label_options[v] if self.label_options and v in self.label_options else None

            # -------------- DETERMINE DISPLAY AND LABEL TYPES ---------------------
            uni_display_type = "rug" if dtype != np.str_ else "stacked_bar" # default
            if display_type and v in display_type:
                uni_display_type = display_type[v]
            label_type = "default"

            num_levels = Defaults.NUM_LEVELS # default num levels

            level_display_types = ["violin", "box", "lumpy beanplot", "spiky beanplot"]
            
            if uni_display_type in level_display_types:
                label_type = "levels"

            if numerical_var_levels and v in numerical_var_levels.keys():
                if numerical_var_levels[v]:
                    label_type="levels"
                    num_levels = numerical_var_levels[v]
                elif uni_display_type == "rug": # v: None - labels are by value only if display is rugplot
                    label_type = "values"
                
            # White lines dividing adjacent bars. Eligible for stacked/horizontal bars at
            # uni_vfill == 1 (bars touch), and for categorical stacked/horizontal bars at
            # any vfill: near vfill=1 the leftover gap can be too small.
            # Draws a divider where the actual gap between two bars is narrower than the divider
            draw_white_dividers = (uni_display_type == "stacked_bar" or uni_display_type == "bar") and (self.uni_vfill == 1 or dtype == np.str_)

            uni = Unibar(
                df=self.data_df,
                weights=self.weights,
                name=v,
                val_type=dtype,
                unibar=self.unibar,
                label=self.label,
                missing=self.missing,
                missing_placeholder=self.missing_placeholder,
                val_order=order,
                min_bar_height=self.min_bar_height_unibar,
                colors=self.colors,
                hi_box=self.hi_box,
                display_type = uni_display_type,
                label_type = label_type,
                num_levels = num_levels,
                label_options=label_opts,
                violin_bw_method=violin_bw_method,
                draw_white_dividers=draw_white_dividers
            )

            self.add_unibar(uni)

    """
        Layout the unibars on the axes
    """
    def layout_unibars(self, same_scale, same_scale_type):
        n = len(self.unibars)
        if n == 0:
            return
        
        
        # ----------------------- set specific drawing parameters for the unibars --------------------------
        # Use margins as fractions of width/height
        edge_x = self.xmargin * self.width * self.scale
        edge_y = self.ymargin * self.height * self.scale

        # Plotting extents
        x_start = edge_x
        x_end = self.width * self.scale - edge_x
        y_start = edge_y
        y_end = self.height * self.scale - edge_y

        x_total = x_end - x_start  # total drawable width
        
        # ------------------- ADJUST VARIABLES FOR DRAWING ---------------------------
        # --- WIDTHS ----
        raw_width = x_total / n                     # slot width for each unibar
        unibar_width = raw_width * self.uni_hfill

        self.unibar_width = unibar_width if self.unibar or self.label else 0

        # Compute leftover spacing inside each slot for connections
        multi_width = raw_width - unibar_width - 2 * self.gap_btwn_uni_multi

        if multi_width < Defaults.MIN_MULTI_WIDTH:
            multi_width = 0
        
        self.multi_width = multi_width

        # Centers of slots (always fill x_start..x_end)
        xs = [x_start + raw_width/2 + i * raw_width for i in range(n)]

        # Assign positions
        for uni, x in zip(self.unibars, xs):
            uni.set_measurements(pos_x=x)
            uni.missing_placeholder = self.missing_placeholder
        
        available_height = (self.height - 2 * self.ymargin * self.height) * self.scale * self.uni_vfill - (Defaults.SPACE_ABOVE_MISSING if self.missing else 0)
        total_occurrences = self.data_df[self.weights].sum() if self.weights else len(self.data_df)
        
        # avoid divide by 0
        if total_occurrences > 0:
            self.bar_unit = available_height / total_occurrences

        missing_padding = 0

        if self.missing:
            missing_occ_sums = [
                sum(v.occurrences for v in uni.values if str(v.id) == self.missing_placeholder)
                for uni in self.unibars
            ]

            max_missing_occ = max(missing_occ_sums)
            max_nonmissing_occ = total_occurrences - min(missing_occ_sums)

            self.bar_unit = available_height / (max_nonmissing_occ + max_missing_occ)

            max_missing_height = max_missing_occ * self.bar_unit

            missing_padding = (max(self.min_bar_height_unibar, max_missing_height) + Defaults.SPACE_ABOVE_MISSING)

        # if there are horizontal bar charts, calculate the bar unit differently.
        max_num_categories = 0
        max_val_occ = 0
        hbar_height = 0
        only_hbars = True

        for uni in self.unibars:
            if uni.display_type == "stacked_bar" or uni.display_type == "rug":
                only_hbars = False
            if uni.display_type == "bar":
                max_val_occ = max(max_val_occ, max(val.occurrences for val in uni.values))
                max_num_categories = max(max_num_categories, len(uni.non_missing_vals))
        if max_num_categories > 0:
            hbar_height = max(max_val_occ * self.bar_unit, self.min_bar_height_unibar)
            # if the horizontal bar charts overlap
            available_height = (self.height - 2 * self.ymargin * self.height) * self.scale
        
            if (hbar_height * max_num_categories > available_height - missing_padding) or only_hbars:
                # recalculate bar unit and hbar_height
                # some algebra
                self.bar_unit = (available_height * self.uni_vfill) / (max_val_occ * max_num_categories)
                if self.missing:
                    self.bar_unit = self.bar_unit / (1 + max_missing_occ * self.uni_vfill)

                nonmissing_height = available_height
                if self.missing:
                    max_missing_height = max_missing_occ * self.bar_unit
                    missing_padding = (max(self.min_bar_height_unibar, max_missing_height) + Defaults.SPACE_ABOVE_MISSING)
                    nonmissing_height -= missing_padding
                
                hbar_height = max(nonmissing_height * self.uni_vfill / max_num_categories, self.min_bar_height_unibar)

        # set bar_unit in unibars, set missing_padding in unibars, set hbar heights, set unibar widths
        for uni in self.unibars:
            uni.set_measurements(width = unibar_width,
                                 hbar_height=hbar_height,
                                 bar_unit=self.bar_unit,
                                 missing_padding=missing_padding)
        
        # determine same_scale positioning. bar_unit / missing_padding are already
        # finalised above (incl. the missing + hbar adjustments), so the padding
        # below is computed against the final bar_unit.
        if same_scale_type and same_scale_type == "numerical":
            # Determine ranges for unibars that should use same_scale
            global_range = None
            if same_scale:
                # Take the min/max across the same_scale group column-by-column
                # (vectorised) rather than gathering every value into one list.
                global_min, global_max = None, None
                for uni_name in same_scale:
                    numeric_vals = pd.to_numeric(self.data_df[uni_name], errors="coerce").dropna()
                    if numeric_vals.empty:
                        continue
                    col_min, col_max = numeric_vals.min(), numeric_vals.max()
                    global_min = col_min if global_min is None else min(global_min, col_min)
                    global_max = col_max if global_max is None else max(global_max, col_max)

                if global_min is not None:
                    # Assign the same global range to all unibars in same_scale
                    global_range = (global_min, global_max)
                
                # set variables so that same_scale variables align with each other.
                # Only unibars whose display draws a *value-specific bar* at min/max
                # (rugplot / stacked bar / lumpy beanplot) need padding reserved for
                # half that bar's height. Box / violin / spiky beanplot draw value 0
                # as a thin point, so they don't contribute to the adjustment.
                bar_like_for_same_scale = {"rug", "stacked_bar", "lumpy beanplot"}
                max_min_occ = 0 # maximum occurrences observed across all values that are at the minimum value on same_scale
                max_max_occ = 0 # maximum occurrences observed across all values that are at the maximum value on same_scale
                for uni in self.unibars:
                    if uni.name in same_scale and uni.display_type in bar_like_for_same_scale:
                        for val in uni.values:
                            if val.id == self.missing_placeholder: continue #skip missing placeholder
                            if val.numeric == global_min:
                                max_min_occ = max(val.occurrences, max_min_occ)
                            if val.numeric == global_max:
                                max_max_occ = max(val.occurrences, max_max_occ)
                # determine the centres of the items that should be at min, max
                min_max_pos = (max_min_occ * self.bar_unit / 2, max_max_occ * self.bar_unit / 2)
                # set the positions of the minimum and maximum values for each unibar in same_scale
                for uni in self.unibars:
                    if uni.name in same_scale:
                        uni.range = global_range
                        uni.min_max_pos = min_max_pos

        elif same_scale_type and same_scale_type == "categorical":
            # determine the positions of the first and last categories to make them line up
            if same_scale:
                # Compute the bottom/top padding from the same_scale group members. The padding reserves half the
                # extreme bar's height so the bottom/top slot's bar edge
                # touches the floor/ceiling, and sharing it across members keeps the
                # shared scale aligned. Non-members get min_max_pos=None and lay out independently, each
                # spanning the full band via the no-same_scale branch.
                max_btm_height = 0
                max_top_height = 0
                for uni in self.unibars:
                    if uni.name not in same_scale or uni.val_type != np.str_:
                        continue
                    if uni.display_type == "bar":
                        # bar charts draw every present value at a fixed hbar_height,
                        # but only reserve padding at an end this member actually
                        # occupies (its bottom/top slot may be an empty merged slot).
                        if uni.non_missing_vals and uni.non_missing_vals[0].occurrences > 0:
                            max_btm_height = max(max_btm_height, hbar_height)
                        if uni.non_missing_vals and uni.non_missing_vals[-1].occurrences > 0:
                            max_top_height = max(max_top_height, hbar_height)
                    else:
                        # Use the member's actual bottommost / topmost rendered value.
                        # The merged value_order may include empty slots; their
                        # occurrences are 0, so they don't inflate the padding.
                        if not uni.non_missing_vals:
                            continue
                        btm_val = uni.non_missing_vals[0]
                        top_val = uni.non_missing_vals[-1]
                        max_btm_height = max(max_btm_height, btm_val.occurrences * self.bar_unit)
                        max_top_height = max(max_top_height, top_val.occurrences * self.bar_unit)
                min_max_pos = (max_btm_height / 2, max_top_height / 2)

                for uni in self.unibars:
                    if uni.name in same_scale:
                        uni.min_max_pos = min_max_pos
        
        # finally, compute the vertical positions
        for uni in self.unibars:
            uni.compute_vertical_positions(
                y_start=y_start,
                y_end=y_end
            )

        # Store useful attributes
        self.y_start = y_start
        self.y_end = y_end
        self.edge_y = edge_y
        self.scale_x = self.scale * self.width
        self.scale_y = self.scale * self.height

    """
        Draws the unibars at the appropriate spots on the axes
    """
    def draw_unibars(self, alpha, ax=None):
        if ax is None:
            _, ax = plt.subplots(figsize=(self.width, self.height))

        # set axes limits
        ax.set_xlim(0, self.scale * self.width)
        ax.set_ylim(0, self.scale * self.height)
        ax.set_yticks([])

        # xticks + labels
        ax.set_xticks([c.pos_x for c in self.unibars])
        ax.tick_params(axis='x', length=0) 
        ax.set_xticklabels([self.display_names.get(c.name, c.name) for c in self.unibars])

        # style the variable names (label_options only styles the axis value labels)
        for label, c in zip(ax.get_xticklabels(), self.unibars):
            opts = self.name_options.get(c.name)
            if opts:
                label.set(**opts)

        # spacing for x ticks
        ax.tick_params(axis='x', which='major', pad=10)

        # draw the unibars
        rect_painter = self.fig_painter
        
        for uni in self.unibars:
            uni.draw(
                ax,
                rectangle_painter=rect_painter,
                alpha=alpha,
            )

        return ax

    def draw_connections(self, alpha, color, ax=None):
        # nothing to draw if no multi width (no room for connections)
        if self.multi_width == 0 or self.connector_fraction == 0:
            return ax

        shape_painter = self.fig_painter

        # For each adjacent pair of unibars, build connection polygons
        for i in range(len(self.unibars) - 1):
            left_uni = self.unibars[i]
            right_uni = self.unibars[i + 1]

            left_name = left_uni.name
            right_name = right_uni.name

            # Group by left, right and color_index to get counts per colour for each pair
            if self.weights is None:
                grouped = (
                    self.data_df
                    .groupby([left_name, right_name, "color_index"], observed=True)
                    .size()
                    .to_dict()
                )
            else:
                grouped = (
                    self.data_df
                    .groupby([left_name, right_name, "color_index"], observed=True)[self.weights]
                    .sum()
                    .to_dict()
                )

            pairs = defaultdict(lambda: [0.0] * len(self.colors))
            for (lv, rv, color_idx), cnt in grouped.items():
                ci = int(color_idx) if str(color_idx).isdigit() else 0
                ci = ci if 0 <= ci < len(self.colors) else 0
                pairs[(lv, rv)][ci] += float(cnt)

            # Build outgoing (from left) and incoming (to right) connection maps
            outgoing = defaultdict(list)
            incoming = defaultdict(list)

            for (lv, rv), wts in pairs.items():
                total_cnt = sum(wts)
                if total_cnt <= 0:
                    continue
                height = total_cnt * self.bar_unit * self.connector_fraction
                outgoing[lv].append((rv, wts, height))
                incoming[rv].append((lv, wts, height))

            # Precompute index map for target values in the right unibar
            right_index = {v.id: idx for idx, v in enumerate(right_uni.values)}

            # --- Compute horizontal vertical centers for left values ---
            for lv, conns in outgoing.items():
                lv_obj = left_uni.get_value_by_id(str(lv))
                if lv_obj is None:
                    continue

                # Sort connections by the order of rv in right_uni.values
                conns.sort(key=lambda c: right_index.get(str(c[0]), 0))

                total_height = lv_obj.occurrences * self.bar_unit
                bottom_y = lv_obj.vert_centre - total_height / 2.0
                current_y = bottom_y

                new_conns = []
                for rv, wts, height in conns:
                    center_y = current_y + height / 2.0 / self.connector_fraction # distribute according to the lv height.
                    new_conns.append((rv, wts, height, center_y))
                    current_y += height / self.connector_fraction # distribute according to the lv height.
                outgoing[lv] = new_conns

            # --- Compute stacked vertical centers for right values ---
            left_index = {v.id: idx for idx, v in enumerate(left_uni.values)}

            for rv, conns in incoming.items():
                rv_obj = right_uni.get_value_by_id(str(rv))
                if rv_obj is None:
                    continue

                # Sort connections by the order of lv in left_uni.values
                conns.sort(key=lambda c: left_index.get(str(c[0]), 0))

                total_height = rv_obj.occurrences * self.bar_unit # distribute according to the rv height.
                bottom_y = rv_obj.vert_centre - total_height / 2.0
                current_y = bottom_y

                new_conns = []
                for lv, wts, height in conns:
                    center_y = current_y + height / 2.0 / self.connector_fraction # distribute according to the rv height.
                    new_conns.append((lv, wts, height, center_y))
                    current_y += height / self.connector_fraction # distribute according to the rv height.
                incoming[rv] = new_conns

            # --- Make same-value connectors horizontal where there is room ---
            shift_l, shift_r = self._align_same_value_connectors(left_uni, right_uni, pairs, outgoing, incoming)
            for lv, s in shift_l.items():
                outgoing[lv] = [(r, w, h, c_y + s) for r, w, h, c_y in outgoing[lv]]
            for rv, s in shift_r.items():
                incoming[rv] = [(l, w, h, c_y + s) for l, w, h, c_y in incoming[rv]]

            # --- Draw connections ---
            left_center_pts, right_center_pts, heights, weights = [], [], [], []

            for (lv, rv), wts in pairs.items():
                total_cnt = sum(wts)
                if total_cnt <= 0:
                    continue

                lv_obj = left_uni.get_value_by_id(str(lv))
                rv_obj = right_uni.get_value_by_id(str(rv))
                if lv_obj is None or rv_obj is None:
                    continue

                # Bars (rug / stacked_bar / beanplots) draw each value as a bar, so
                # connections are stacked to fill that bar's height. Box/violin draw
                # the value as a point, so connections CENTRE-ATTACH at the value's
                # vert_centre and fan out to their targets (parallel-coordinate style).
                if left_uni.display_type in Defaults.CENTER_ATTACH_DISPLAYS:
                    ly = lv_obj.vert_centre
                else:
                    ly = next((c_y for r, _, _, c_y in outgoing[lv] if r == rv), lv_obj.vert_centre)
                if right_uni.display_type in Defaults.CENTER_ATTACH_DISPLAYS:
                    ry = rv_obj.vert_centre
                else:
                    ry = next((c_y for l, _, _, c_y in incoming[rv] if l == lv), rv_obj.vert_centre)

                lx = left_uni.pos_x + self.unibar_width / 2 + self.gap_btwn_uni_multi
                rx = right_uni.pos_x - self.unibar_width / 2 - self.gap_btwn_uni_multi

                left_center_pts.append((lx, ly))
                right_center_pts.append((rx, ry))
                # min_bar_height_connectors floors the drawn thickness only (not the
                # stacking math above), so a too-thin connector stays centred but renders
                # visibly. The floor is absolute - independent of connector_fraction.
                h = total_cnt * self.bar_unit * self.connector_fraction
                heights.append(max(h, self.min_bar_height_connectors))
                weights.append(wts)

            if left_center_pts:
                colors = [color] * len(self.colors) if color else self.colors
                shape_painter.plot(
                    ax=ax,
                    alpha=alpha,
                    left_center_pts=left_center_pts,
                    right_center_pts=right_center_pts,
                    heights=heights,
                    colors=colors,
                    weights=weights,
                    orientation="stacked",
                )

        return ax
    def _align_same_value_connectors(self, left_uni, right_uni, pairs, outgoing, incoming):
        """
            Between two neighbouring same_scale unibars, a value sits at the same height on
            both axes, but its connector stacks differ in size, so the v -> v connector
            usually slants. Slide the whole stack of value v (left outgoing and/or right
            incoming, by default half each) so that v -> v is horizontal. Thickness and
            stacking order are untouched; only the stack's position moves.

            A shift is accepted only if (1) the horizontal connector still points into
            the value's bar on both sides, and (2) the moved stack does not overlap a
            neighbouring value's stack more than before and stays inside the axes;
            otherwise the stack keeps its default position.

            Returns ({lv: shift} for the left side, {rv: shift} for the right side).
        """
        shift_l, shift_r = {}, {}
        if left_uni.name not in self.same_scale or right_uni.name not in self.same_scale:
            return shift_l, shift_r

        l_centre = left_uni.display_type in Defaults.CENTER_ATTACH_DISPLAYS
        r_centre = right_uni.display_type in Defaults.CENTER_ATTACH_DISPLAYS
        if l_centre and r_centre:  # both ends attach at vert_centre: already horizontal
            return shift_l, shift_r

        eps = 1e-9
        y_max = self.scale * self.height
        shifts_by_id = {id(left_uni): {}, id(right_uni): {}}

        def extent(val, shift):
            half = val.occurrences * self.bar_unit / 2.0
            return val.vert_centre - half + shift, val.vert_centre + half + shift

        def fits(uni, val, s):
            shifts = shifts_by_id[id(uni)]
            lo0, hi0 = extent(val, 0.0)
            lo, hi = lo0 + s, hi0 + s
            if lo < min(0.0, lo0) - eps or hi > max(y_max, hi0) + eps:
                return False
            for other in uni.values:
                if other is val or other.occurrences <= 0:
                    continue
                olo, ohi = extent(other, shifts.get(other.id, 0.0))
                before = max(0.0, min(hi0, ohi) - max(lo0, olo))
                after = max(0.0, min(hi, ohi) - max(lo, olo))
                if after > before + eps:
                    return False
            return True

        for (lv, rv) in pairs:
            if lv != rv:
                continue
            lv_obj = left_uni.get_value_by_id(str(lv))
            rv_obj = right_uni.get_value_by_id(str(rv))
            if lv_obj is None or rv_obj is None or abs(lv_obj.vert_centre - rv_obj.vert_centre) > eps:
                continue

            yl = lv_obj.vert_centre if l_centre else next((c for r, _, _, c in outgoing[lv] if r == rv), None)
            yr = rv_obj.vert_centre if r_centre else next((c for l, _, _, c in incoming[rv] if l == lv), None)
            if yl is None or yr is None:
                continue
            d = yr - yl
            if abs(d) < eps:
                continue

            # Prefer splitting the move between both ends; fall back to moving one end only.
            for sl, sr in ((d / 2.0, -d / 2.0), (d, 0.0), (0.0, -d)):
                if (l_centre and sl) or (r_centre and sr):
                    continue
                # The horizontal connector must still point into the value's bar on
                # both sides, otherwise it reads as belonging to a different value.
                y_new = yl + sl
                if not l_centre and not (extent(lv_obj, 0.0)[0] - eps <= y_new <= extent(lv_obj, 0.0)[1] + eps):
                    continue
                if not r_centre and not (extent(rv_obj, 0.0)[0] - eps <= y_new <= extent(rv_obj, 0.0)[1] + eps):
                    continue
                if (not sl or fits(left_uni, lv_obj, sl)) and (not sr or fits(right_uni, rv_obj, sr)):
                    if sl:
                        shift_l[lv] = sl
                        shifts_by_id[id(left_uni)][lv_obj.id] = sl
                    if sr:
                        shift_r[rv] = sr
                        shifts_by_id[id(right_uni)][rv_obj.id] = sr
                    break

        return shift_l, shift_r
