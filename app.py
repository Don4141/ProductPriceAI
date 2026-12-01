
import logging
import queue
import threading
import math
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
    """
    Capture agent execution logs and place them in a queue
    for real-time display in the Gradio interface.
    """

    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        self.log_queue.put(self.format(record))


# ============================================================
# ProductPrice.ai Application
# ============================================================

class App:
    """
    Interactive Gradio interface for the ProductPrice.ai
    multi-agent ensemble price prediction framework.
    """

    def __init__(self, collection):
        """
        Initialize the application with an existing
        ChromaDB collection.
        """
        self.collection = collection
        self.agent = None

    # --------------------------------------------------------
    # Ensemble Agent Initialization
    # --------------------------------------------------------

    def get_agent(self):
        """
        Initialize the Ensemble Agent once and reuse it
        for subsequent price predictions.
        """
        if self.agent is None:
            self.agent = EnsembleAgent(self.collection)

        return self.agent

    # --------------------------------------------------------
    # Product Price Comparison
    # --------------------------------------------------------

    def price_plot(self, estimate=None, listed_price=None):
        """
        Generate an interactive bar chart comparing the
        estimated product price with the listed price.
        """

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
    # Product Price Prediction and Execution Logging
    # --------------------------------------------------------

    def predict(self, description, listed_price, history):
        """
        Generate a product price estimate using the Ensemble
        Agent while streaming execution logs to the interface.
        """

        # Validate user input
        description = (description or "").strip()

        if not description:
            raise gr.Error("Please enter a product description.")

        if listed_price is not None:
            if not math.isfinite(listed_price) or listed_price <= 0:
                raise gr.Error("Enter a valid positive listed price.")

        # Initialize queues for logs and prediction results
        log_queue = queue.Queue()
        result_queue = queue.Queue()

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

        logs = []
        history = list(history or [])

        def worker():
            """
            Execute the Ensemble Agent in a background thread.
            """

            try:
                estimate = float(
                    self.get_agent().price(description)
                )

                # Validate the predicted price
                if not math.isfinite(estimate) or estimate <= 0:
                    raise ValueError("Invalid price estimate.")

                result_queue.put((estimate, None))

            except Exception as error:
                logger.exception("Product price prediction failed.")
                result_queue.put((None, error))

        thread = threading.Thread(
            target=worker,
            daemon=True
        )

        try:
            thread.start()

            # Display the initial prediction status
            yield (
                "Predicting...",
                "",
                "Initializing prediction framework...",
                self.price_plot(),
                history,
                history
            )

            # Stream execution logs during inference
            while thread.is_alive() or not log_queue.empty():

                try:
                    logs.append(log_queue.get(timeout=0.2))

                    yield (
                        "Predicting...",
                        "",
                        "\n".join(logs[-100:]),
                        gr.skip(),
                        gr.skip(),
                        gr.skip()
                    )

                except queue.Empty:
                    continue

            thread.join()

            # Retrieve the prediction result
            try:
                estimate, error = result_queue.get_nowait()

            except queue.Empty:
                estimate = None
                error = RuntimeError("No prediction result returned.")

            # Handle unsuccessful predictions
            if error is not None:

                yield (
                    "Prediction failed",
                    "",
                    "\n".join(logs[-100:]),
                    self.price_plot(),
                    history,
                    history
                )

                return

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

            # Return the prediction and updated interface
            yield (
                f"${estimate:,.2f}",
                comparison,
                "\n".join(logs[-100:]),
                self.price_plot(estimate, listed_price),
                history,
                history
            )

        finally:
            # Remove the temporary handler to prevent duplicate logs
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
            handler.close()

    # --------------------------------------------------------
    # Three-Dimensional Semantic Embedding Visualization
    # --------------------------------------------------------

    def get_embedding_plot(self, max_datapoints=800):
        """
        Retrieve a subset of product embeddings from ChromaDB
        and project them into three-dimensional space using t-SNE.
        """

        # Retrieve existing embeddings and associated metadata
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

        # Organize projected embeddings and product information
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

    def build(self):
        """
        Construct the interactive ProductPrice.ai interface.
        """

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
                        value=None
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
                fn=self.predict,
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
                concurrency_limit=1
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

    def run(self, share=False, auth=None):
        """
        Launch the ProductPrice.ai Gradio application.
        """

        return self.build().queue().launch(
            share=share,
            auth=auth,
            inbrowser=False
        )
