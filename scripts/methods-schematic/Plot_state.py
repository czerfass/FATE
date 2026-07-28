from manim import * 
class PlotState:
    colors: list = [PURPLE, GREEN, BLUE, ORANGE, RED, DARK_BROWN]
    forecast_names = [ 'Persistence','No Forecast', 'Climatology', 
                      'GLORYs', 'GLORYs + Bias', 'GLORYs + Bias + Persistence']
    currents_names =  ['Climatology', 'GLORYs', 'GLORYs + bias']
    current_color = 0
    currents_name_idx = 0
    dFAD_name = ''
    starttime_str = ''
    legend_items = []
    added_labels = set()
    forecast_length = 4 

    def Next_color(self):
        self.current_color = (self.current_color + 1) % len(self.colors)
        return self.current_color
    def Next_currents_name(self):
        self.currents_name_idx = (self.currents_name_idx +1)% len(self.currents_names)
        return self.currents_name_idx
    def add_legend_entry(self, color, label, dashed=False):
            if label in self.added_labels:
                return
            self.added_labels.add(label)
            line = (DashedLine(LEFT * 0.3, RIGHT * 0.3, color=color, stroke_width=3)
                    if dashed else Line(LEFT * 0.3, RIGHT * 0.3, color=color, stroke_width=3))
            self.legend_items.append(VGroup(line, Text(label, color=BLACK, font_size=16)).arrange(RIGHT, buff=0.12))
    
    def reset(self):
        self.current_color = 0
        self.currents_name_idx = 0
        self.legend_items = []
        self.added_labels = set()