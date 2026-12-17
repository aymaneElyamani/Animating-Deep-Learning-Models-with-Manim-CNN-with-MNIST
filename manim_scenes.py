from manim import *


class RNNAnimation(Scene):
    def construct(self):
        title = Text("RNN: recurrent information flow", font_size=36)
        title.to_edge(UP)
        self.play(Write(title))

        cells = [RoundedRectangle(width=1.2, height=1.2) for _ in range(4)]
        arrows = []
        positions = [-4.5, -1.5, 1.5, 4.5]
        for i, (cell, x) in enumerate(zip(cells, positions)):
            cell.move_to(RIGHT * x)
            label = Text(str(i + 1), font_size=24).move_to(cell)
            cell.label = label
            self.play(Create(cell), Write(label))
        for left, right in zip(cells, cells[1:]):
            arrow = Arrow(left.get_right(), right.get_left(), buff=0.1)
            arrows.append(arrow)
            self.play(Create(arrow))

        hidden = Text("hidden state h_t", color=YELLOW, font_size=28)
        hidden.next_to(cells[1], DOWN)
        self.play(Write(hidden))
        for i, cell in enumerate(cells):
            self.play(cell.animate.set_fill(BLUE, opacity=0.35), run_time=0.35)
            self.play(hidden.animate.move_to(cell.get_bottom() + DOWN * 0.6))
        self.wait()


class LSTMAnimation(Scene):
    def construct(self):
        title = Text("LSTM: gates control memory", font_size=36)
        title.to_edge(UP)
        self.play(Write(title))

        gates = VGroup(
            RoundedRectangle(width=2.2, height=1.0).set_fill(RED, opacity=0.35),
            RoundedRectangle(width=2.2, height=1.0).set_fill(YELLOW, opacity=0.35),
            RoundedRectangle(width=2.2, height=1.0).set_fill(GREEN, opacity=0.35),
        )
        names = VGroup(
            Text("Forget", font_size=22),
            Text("Input", font_size=22),
            Text("Output", font_size=22),
        )
        gates.arrange(RIGHT, buff=0.5).move_to(UP)
        for rect, name in zip(gates, names):
            name.move_to(rect)
        self.play(Create(gates), Write(names))

        cell = RoundedRectangle(width=8, height=1.5)
        cell.move_to(DOWN * 1)
        cell_label = Text("Long-term memory c_t", font_size=28).move_to(cell)
        self.play(Create(cell), Write(cell_label))

        equations = VGroup(
            Text("f_t = sigmoid(W_f [h, x])", font_size=24),
            Text("i_t = sigmoid(W_i [h, x])", font_size=24),
            Text("o_t = sigmoid(W_o [h, x])", font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT).scale(0.9).next_to(cell, DOWN)
        self.play(Write(equations))
        self.wait()


class CNNPipelineAnimation(Scene):
    def construct(self):
        title = Text("CNN pipeline: 134", font_size=36)
        title.to_edge(UP)
        self.play(Write(title))

        stages = [
            ("1  3  4", BLUE),
            ("Convolution", ORANGE),
            ("Feature maps", PURPLE),
            ("Probabilities", GREEN),
        ]
        boxes = VGroup()
        for text, color in stages:
            box = VGroup(
                RoundedRectangle(width=2.2, height=1.2, color=color),
                Text(text, font_size=22),
            )
            boxes.add(box)
        boxes.arrange(RIGHT, buff=0.45)
        self.play(FadeIn(boxes))

        for i in range(len(boxes) - 1):
            arrow = Arrow(
                boxes[i].get_right(),
                boxes[i + 1].get_left(),
                buff=0.08,
            )
            self.play(Create(arrow))

        probabilities = VGroup(*[
            VGroup(
                Text(str(d), font_size=20),
                Rectangle(width=0.12, height=max(0.1, value), color=GREEN),
            ).arrange(DOWN)
            for d, value in enumerate([0.4, 0.1, 0.2, 0.95, 0.3, 0.2, 0.15, 0.1, 0.25, 0.8])
        ]).arrange(RIGHT, buff=0.15).next_to(title, DOWN).shift(DOWN * 1.0)
        self.play(FadeOut(boxes))
        self.play(FadeIn(probabilities))
        self.wait()
