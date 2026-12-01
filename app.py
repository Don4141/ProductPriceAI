import logging
import queue
import threading
import math
import time
import re

from collections import deque

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from sklearn.manifold import TSNE
from agents.ensemble_agent import EnsembleAgent


# ============================================================
# Logging Handler
# ============================================================

class QueueHandler(logging.Handler):
    """Capture agent execution logs for display in the UI."""

    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        message = self.format(record)

        # Remove ANSI color codes from console log messages
        message = re.sub(r"\x1b\[[0-9;]*m", "", message)

        self.log_queue.put(message)


# ============================================================
# ProductPrice.ai Application
# ============================================================

class App:
    """
    Interactive Gradio interface for the ProductPrice.ai
    multi-agent ensemble price prediction framework.
    """

    def __init__(self, collection):
        """Initialize the application with an existing collection."""

        self.collection = collection
        self.agent = None

    # --------------------------------------------------------
    # Ensemble Agent Initialization
    # --------------------------------------------------------

    def get_agent(self):
        """Initialize the Ensemble Agent once and reuse it."""

        if self.agent is None:

            print("Initializing Ensemble Agent...", flush=True)

            self.agent = EnsembleAgent(self.collection)

            print("Ensemble Agent initialized.", flush=True)

        return self.agent

    # --------------------------------------------------------
    # Product Price Comparison
    # --------------------------------------------------------

    def price_plot(self, estimate=None, listed_price=None):
        """Generate a bar chart comparing product prices."""

        labels, prices, colors = [], [], []

        if estimate is not None:
            labels.append("Estimated Price")
            prices.append(estimate)
            colors.append("#2563EB")

        if listed_price is not None:
            labels.append("Listed Price")
            prices.append(listed_price)
            colors.append("#94A3B8")

        fig = go.Figure(
            go.Bar(
                x=labels,
                y=prices,
                text=[f"${p:,.2f}" for p in prices],
                textposition="auto",
                marker_color=colors
            )
        )

        fig.update_layout(
            title="Product Price Comparison",
            yaxis_title="Price (USD)",
            yaxis=dict(rangemode="tozero"),
            template="plotly_white",
            height=350,
            showlegend=False,
            margin=dict(l=40, r=20, t=50, b=40)
        )

        return fig

    # --------------------------------------------------------
    # Diagnostic Test: Static Output Rendering
    # --------------------------------------------------------

    def test_prediction(self, description, listed_price, history):
        """
        Test Gradio output rendering without executing the agents.
        """

        print("Static output test started.", flush=True)

        estimate = 123.03
        history = list(history or [])

        history.append([
            "[TEST] " + (description or "Example product"),
            estimate,
            None,
            None
        ])

        print("Returning static test outputs.", flush=True)

        return (
            f"${estimate:,.2f}",
            "Diagnostic test — not a model prediction.",
            "Static output rendering test completed.",
            self.price_plot(estimate),
            history,
            history
        )

    # --------------------------------------------------------
    # Diagnostic Test: Generator Streaming
    # --------------------------------------------------------

    def test_streaming(self, description, listed_price, history):
        """
        Test generator-based streaming independently of inference.
        """

        print("Generator streaming test started.", flush=True)

        yield (
            "Testing...",
            "",
            "Testing generator streaming...",
            gr.skip(),
            gr.skip(),
            gr.skip()
        )

        time.sleep(2)

        print("Returning generator test outputs.", flush=True)

        yield (
            "$123.03",
            "Diagnostic test — not a model prediction.",
            "Generator streaming completed successfully.",
            self.price_plot(123.03),
            gr.skip(),
            gr.skip()
        )

    # --------------------------------------------------------
    # Product Price Prediction and Execution Logging
    # --------------------------------------------------------

    def predict(self, description, listed_price, history):
        """
        Execute ensemble inference and stream agent execution
        logs and prediction results to the Gradio interface.
        """

        print("Prediction callback started.", flush=True)

        # Validate product description
        description = (description or "").strip()

        if not description:
            raise gr.Error("Please enter a product description.")

        # Treat zero as an unspecified listed price
        if listed_price == 0:
            listed_price = None

        # Validate listed price when provided
        if listed_price is not None:
            if not math.isfinite(listed_price) or listed_price <= 0:
                raise gr.Error("Enter a valid positive listed price.")

        history = list(history or [])

        # Initialize queues for logs and prediction results
        log_queue = queue.Queue()
        result_queue = queue.Queue()

        # Retain only the most recent 100 displayed log messages
        logs = deque(maxlen=100)

        # Configure temporary logging handler
        handler = QueueHandler(log_queue)

        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(message)s",
                datefmt="%H:%M:%S"
            )
        )

        logger = logging.getLogger()
        previous_level = logger.level

        logger.setLevel(logging.INFO)
        logger.addHandler(handler)

        def worker():
            """Execute ensemble inference in a background thread."""

            try:
                print("Background inference started.", flush=True)

                estimate = float(
                    self.get_agent().price(description)
                )

                # Validate the predicted price
                if not math.isfinite(estimate) or estimate <= 0:
                    raise ValueError("Invalid price estimate.")

                result_queue.put((estimate, None))

                print(
                    f"Background inference completed: ${estimate:,.2f}",
                    flush=True
                )

            except Exception as error:
                logger.exception("Product price prediction failed.")
                result_queue.put((None, error))

        thread = threading.Thread(
            target=worker,
            daemon=True
        )

        try:

            # Display the initial status before starting inference
            yield (
                "Predicting...",
                "",
                "Initializing prediction framework...",
                gr.skip(),
                gr.skip(),
                gr.skip()
            )

            print("Initial UI update yielded.", flush=True)

            # Start background inference
            thread.start()

            # Stream agent execution logs during inference
            while thread.is_alive() or not log_queue.empty():

                try:
                    message = log_queue.get(timeout=0.2)
                    logs.append(message)

                except queue.Empty:
                    continue

                # Collect available messages before updating the UI
                while True:
                    try:
                        logs.append(log_queue.get_nowait())

                    except queue.Empty:
                        break

                yield (
                    "Predicting...",
                    "",
                    "\n".join(logs),
                    gr.skip(),
                    gr.skip(),
                    gr.skip()
                )

            thread.join()

            print("Background worker finished.", flush=True)

            # Retrieve the completed prediction
            try:
                estimate, error = result_queue.get_nowait()

            except queue.Empty:
                raise RuntimeError("No prediction result returned.")

            # Handle unsuccessful predictions
            if error is not None:
                raise RuntimeError("Ensemble inference failed.") from error

            # Calculate the difference between listed and estimated prices
            difference = (
                listed_price - estimate
                if listed_price is not None
                else None
            )

            comparison = "No listed price provided."

            if difference is not None:

                percentage = 100 * difference / estimate

                comparison = (
                    f"Listed − Estimated: ${difference:+,.2f}"
                    f" ({percentage:+.2f}%)"
                )

            # Record the completed prediction
            history.append([
                description,
                round(estimate, 2),
                listed_price,
                round(difference, 2)
                if difference is not None
                else None
            ])

            logs.append(
                f"ProductPrice.ai completed - "
                f"estimated price: ${estimate:,.2f}"
            )

            # Generate the final comparison plot
            print("Generating comparison plot...", flush=True)

            figure = self.price_plot(estimate, listed_price)

            print("Comparison plot generated.", flush=True)
            print("Returning prediction outputs to Gradio...", flush=True)

            # Return the final prediction and updated interface
            yield (
                f"${estimate:,.2f}",
                comparison,
                "\n".join(logs),
                figure,
                history,
                history
            )

            print("Final generator yield resumed.", flush=True)

        except Exception as error:

            logger.exception("Gradio prediction callback failed.")

            logs.append(
                "Prediction failed. Check the Colab console for details."
            )

            yield (
                "Prediction failed",
                "",
                "\n".join(logs),
                gr.skip(),
                gr.skip(),
                gr.skip()
            )

            raise gr.Error(
                "Unable to complete the prediction. "
                "Check the Colab console for details."
            ) from error

        finally:

            # Remove the temporary logging handler
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
            handler.close()

            print("Prediction callback cleanup completed.", flush=True)

    # --------------------------------------------------------
    # Three-Dimensional Semantic Embedding Visualization
    # --------------------------------------------------------

    def get_embedding_plot(self, max_datapoints=800):
        """
        Retrieve existing ChromaDB embeddings and project
        them into three-dimensional space using t-SNE.
        """

        # Retrieve embeddings and associated product information
        results = self.collection.get(
            limit=max_datapoints,
            include=["embeddings", "metadatas", "documents"]
        )

        if results["embeddings"] is None:
            raise gr.Error("No embeddings were retrieved.")

        embeddings = np.asarray(results["embeddings"])

        if embeddings.ndim != 2 or len(embeddings) < 3:
            raise gr.Error("Insufficient embeddings for visualization.")

        # Reduce high-dimensional embeddings to three dimensions
        vectors = TSNE(
            n_components=3,
            perplexity=min(30, len(embeddings) - 1),
            init="random",
            random_state=42
        ).fit_transform(embeddings)

        # Organize projected embeddings and product metadata
        df = pd.DataFrame({
            "X": vectors[:, 0],
            "Y": vectors[:, 1],
            "Z": vectors[:, 2],
            "Category": [
                (metadata or {}).get("category", "Unknown")
                for metadata in results["metadatas"]
            ],
            "Description": [
                (document or "")[:150]
                for document in results["documents"]
            ]
        })

        # Generate an interactive 3D scatterplot
        fig = px.scatter_3d(
            df,
            x="X",
            y="Y",
            z="Z",
            color="Category",
            hover_name="Description",
            title="3D Semantic Product Embeddings",
            template="plotly_white",
            labels={
                "X": "t-SNE Dimension 1",
                "Y": "t-SNE Dimension 2",
                "Z": "t-SNE Dimension 3"
            }
        )

        fig.update_traces(
            marker=dict(size=3, opacity=0.7)
        )

        fig.update_layout(
            height=500,
            margin=dict(l=0, r=0, b=0, t=50),
            scene=dict(
                aspectmode="manual",
                aspectratio=dict(x=1.5, y=1.5, z=1),
                camera=dict(
                    eye=dict(x=1.6, y=1.6, z=0.8)
                )
            )
        )

        return fig

    # --------------------------------------------------------
    # Gradio User Interface
    # --------------------------------------------------------

    def build(self, mode="production"):
        """
        Construct the ProductPrice.ai interface.

        Modes:
            production: Execute actual ensemble inference.
            static: Test static output rendering.
            streaming: Test generator-based output streaming.
        """

        callbacks = {
            "production": self.predict,
            "static": self.test_prediction,
            "streaming": self.test_streaming
        }

        if mode not in callbacks:
            raise ValueError(f"Unsupported application mode: {mode}")

        with gr.Blocks(
            title="ProductPrice.ai",
            fill_width=True
        ) as ui:

            # Maintain session-specific prediction history
            history = gr.State([])

            # Application title and description
            gr.Markdown(
                """
                # ProductPrice.ai
                ### Multi-Agent AI Price Prediction Framework

                Estimate product prices using a fine-tuned
                Llama 3.2-3B model, GPT-5.1 with Retrieval-Augmented
                Generation, and a trained Artificial Neural Network.
                """
            )

            if mode != "production":
                gr.Markdown(
                    f"**Diagnostic mode: {mode.upper()}** — "
                    "No predictive models will be executed."
                )

            # ------------------------------------------------
            # Product Input and Prediction Results
            # ------------------------------------------------

            with gr.Row():

                with gr.Column(scale=2):

                    description = gr.Textbox(
                        label="Product Description",
                        placeholder=(
                            "Enter product name, brand, features "
                            "and relevant specifications..."
                        ),
                        lines=5
                    )

                    listed_price = gr.Number(
                        label="Listed Price (USD) — Optional",
                        value=0,
                        minimum=0,
                        info="Leave at 0 if the listed price is unknown."
                    )

                    predict_button = gr.Button(
                        "Predict Product Price",
                        variant="primary"
                    )

                    gr.Examples(
                        examples=[
                            [
                                "HyperX QuadCast USB condenser "
                                "microphone for gaming and streaming"
                            ],
                            [
                                "Shure MV7+ professional podcast "
                                "microphone with USB-C and XLR outputs"
                            ],
                            [
                                "Sony WH-1000XM5 wireless "
                                "noise-canceling headphones"
                            ]
                        ],
                        inputs=[description]
                    )

                with gr.Column(scale=1):

                    estimate = gr.Textbox(
                        label="Estimated Product Price (USD)",
                        interactive=False
                    )

                    comparison = gr.Textbox(
                        label="Price Comparison",
                        interactive=False
                    )

            # ------------------------------------------------
            # Execution Logs and Price Visualization
            # ------------------------------------------------

            with gr.Row():

                with gr.Column(scale=1):

                    logs = gr.Textbox(
                        label="Multi-Agent Execution Logs",
                        lines=15,
                        max_lines=20,
                        interactive=False,
                        autoscroll=True
                    )

                with gr.Column(scale=1):

                    plot = gr.Plot(
                        value=self.price_plot(),
                        label="Product Price Comparison"
                    )

            # ------------------------------------------------
            # Prediction History
            # ------------------------------------------------

            gr.Markdown("### Prediction History")

            history_table = gr.Dataframe(
                headers=[
                    "Product Description",
                    "Estimated Price ($)",
                    "Listed Price ($)",
                    "Difference ($)"
                ],
                datatype=[
                    "str",
                    "number",
                    "number",
                    "number"
                ],
                value=[],
                wrap=True,
                interactive=False,
                max_height=400
            )

            # ------------------------------------------------
            # Semantic Embedding Visualization
            # ------------------------------------------------

            with gr.Accordion(
                "Explore Semantic Product Embeddings",
                open=False
            ):

                gr.Markdown(
                    "Explore the semantic relationships among "
                    "a subset of product embeddings stored in ChromaDB."
                )

                embedding_button = gr.Button(
                    "Visualize 3D Product Embeddings"
                )

                embedding_plot = gr.Plot(
                    label="Semantic Product Embeddings"
                )

                embedding_button.click(
                    fn=self.get_embedding_plot,
                    inputs=[],
                    outputs=[embedding_plot]
                )

            # ------------------------------------------------
            # Prediction Event
            # ------------------------------------------------

            predict_button.click(
                fn=callbacks[mode],
                inputs=[
                    description,
                    listed_price,
                    history
                ],
                outputs=[
                    estimate,
                    comparison,
                    logs,
                    plot,
                    history_table,
                    history
                ],
                concurrency_limit=1,
                show_progress="hidden"
            )

            # Application disclaimer
            gr.Markdown(
                """
                *Prices are AI-generated estimates based on learned
                pricing relationships and retrieved product information.
                They do not represent verified real-time retail prices.*
                """
            )

        return ui

    # --------------------------------------------------------
    # Application Launch
    # --------------------------------------------------------

    def run(self, share=False, auth=None, mode="production"):
        """Launch the ProductPrice.ai Gradio application."""

        return self.build(mode=mode).queue().launch(
            share=share,
            auth=auth,
            inbrowser=False,
            debug=True,
            show_error=True
        )
