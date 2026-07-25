"""
CampusRadar End-to-End Evaluation Pipeline

This script evaluates the complete recommendation pipeline.

Flow

1. Load datasets
2. Ingest candidates
3. Ingest internships
4. Run Internship -> Candidate recommendations
5. Run Candidate -> Internship recommendations
6. Evaluate using RAGAS
7. Generate reports

Run

python evaluation/pipeline_test.py
"""

import json
import sys
from pathlib import Path

from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.embeddings import embeddings as app_embeddings
from app.ai.llm import llm as app_llm

from app.core.config import settings

from app.models.schemas import IngestRequest

from app.services.ingest_service import ingest_document

from app.graph.recommendation_graph import recommendation_graph


ragas_llm = LangchainLLMWrapper(app_llm)
ragas_embeddings = LangchainEmbeddingsWrapper(app_embeddings)


# ================================================================
# PATHS
# ================================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CANDIDATE_DATASET = DATASET_DIR / "candidate_dataset.json"

INTERNSHIP_DATASET = DATASET_DIR / "internship_dataset.json"

GROUND_TRUTH_CANDIDATES = (
    DATASET_DIR / "ground_truth_candidates.json"
)

GROUND_TRUTH_INTERNSHIPS = (
    DATASET_DIR / "ground_truth_internships.json"
)


# ================================================================
# LOAD DATASETS
# ================================================================


def load_json(path: Path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


candidate_dataset = load_json(
    CANDIDATE_DATASET
)

internship_dataset = load_json(
    INTERNSHIP_DATASET
)

ground_truth_candidates = load_json(
    GROUND_TRUTH_CANDIDATES
)

ground_truth_internships = load_json(
    GROUND_TRUTH_INTERNSHIPS
)


# ================================================================
# CREATE LOOKUP TABLES
# ================================================================


candidate_lookup = {

    candidate["candidate_id"]: candidate

    for candidate in candidate_dataset
}


internship_lookup = {

    internship["internship_id"]: internship

    for internship in internship_dataset
}

candidate_profile_lookup = {
    candidate["candidate_id"]: candidate["content"]
    for candidate in candidate_dataset
}

internship_profile_lookup = {
    internship["internship_id"]: internship["content"]
    for internship in internship_dataset
}

candidate_ground_truth = {

    item["candidate_id"]: item["expected_internships"]

    for item in ground_truth_internships
}


internship_ground_truth = {

    item["internship_id"]: item["expected_candidates"]

    for item in ground_truth_candidates
}


# ================================================================
# INGEST DATA
# ================================================================


def ingest_candidates():

    print("\nIngesting Candidates...\n")

    for candidate in candidate_dataset:

        request = IngestRequest(

            document_id=candidate["candidate_id"],

            document_type="candidate",

            content=candidate["content"]

        )

        ingest_document(request)

    print(

        f"{len(candidate_dataset)} candidates ingested."

    )


def ingest_internships():

    print("\nIngesting Internships...\n")

    for internship in internship_dataset:

        request = IngestRequest(

            document_id=internship["internship_id"],

            document_type="internship",

            content=internship["content"]

        )

        ingest_document(request)

    print(

        f"{len(internship_dataset)} internships ingested."

    )


def ingest_all():

    ingest_candidates()

    ingest_internships()


# ================================================================
# RESULT CONTAINERS
# ================================================================

results = []

ragas_rows = []

metric_rows = []

# ================================================================
# INTERNSHIP -> CANDIDATE RECOMMENDATION
# ================================================================


def evaluate_candidate_recommendations():

    print("\nRunning Internship -> Candidate Recommendations\n")

    for internship in internship_dataset:

        internship_id = internship["internship_id"]

        internship_profile = internship["content"]

        expected_candidate_ids = internship_ground_truth.get(
            internship_id,
            []
        )

        expected_candidates = [
            candidate_profile_lookup[candidate_id]
            for candidate_id in expected_candidate_ids
        ]

        print(f"Evaluating {internship_id}")

        state = recommendation_graph.invoke(
            {
                "source_profile": internship_profile,
                "target_document_type": "candidate",
                "retrieved_profiles": [],
                "ranked_profiles": [],
                "recommendations": [],
                "reflection": {},
                "retry": False
            }
        )

        retrieved_profiles = state.get(
            "retrieved_profiles",
            []
        )

        ranked_profiles = state.get(
            "ranked_profiles",
            []
        )

        recommendations = state.get(
            "recommendations",
            []
        )

        reflection = state.get(
            "reflection",
            {}
        )

        ragas_rows.append(
            {
                "user_input": internship_profile,
                "retrieved_contexts": retrieved_profiles,
                "response": "\n\n".join(recommendations),
                "reference": "\n\n".join(expected_candidates)
            }
        )

        results.append(
            {
                "query_type": "internship_to_candidate",

                "query_id": internship_id,

                "retrieved_profiles": retrieved_profiles,

                "ranked_profiles": ranked_profiles,

                "reflection": reflection,

                "expected_candidates": expected_candidate_ids,
    "predicted_candidates": recommendations
            }
        )


# ================================================================
# CANDIDATE -> INTERNSHIP RECOMMENDATION
# ================================================================


def evaluate_internship_recommendations():

    print("\nRunning Candidate -> Internship Recommendations\n")

    for candidate in candidate_dataset:

        candidate_id = candidate["candidate_id"]

        candidate_profile = candidate["content"]

        expected_internship_ids = candidate_ground_truth.get(
            candidate_id,
            []
        )

        expected_internships = [
            internship_profile_lookup[internship_id]
            for internship_id in expected_internship_ids
        ]

        print(f"Evaluating {candidate_id}")

        state = recommendation_graph.invoke(
            {
                "source_profile": candidate_profile,
                "target_document_type": "internship",
                "retrieved_profiles": [],
                "ranked_profiles": [],
                "recommendations": [],
                "reflection": {},
                "retry": False
            }
        )

        retrieved_profiles = state.get(
            "retrieved_profiles",
            []
        )

        ranked_profiles = state.get(
            "ranked_profiles",
            []
        )

        recommendations = state.get(
            "recommendations",
            []
        )

        reflection = state.get(
            "reflection",
            {}
        )

        ragas_rows.append(
            {
                "user_input": candidate_profile,
                "retrieved_contexts": retrieved_profiles,
                "response": "\n\n".join(recommendations),
                "reference": "\n\n".join(expected_internships)
            }
        )

        results.append(
            {
                "query_type": "candidate_to_internship",

                "query_id": candidate_id,

                "retrieved_profiles": retrieved_profiles,

                "ranked_profiles": ranked_profiles,

                "reflection": reflection,

                "expected_internships": expected_internship_ids,

                "predicted_internships": recommendations
            }
        )


# ================================================================
# RUN COMPLETE PIPELINE
# ================================================================


def execute_pipeline():

    ingest_all()

    evaluate_candidate_recommendations()

    evaluate_internship_recommendations()

# ================================================================
# RAGAS EVALUATION
# ================================================================


def run_ragas():

    print("\nRunning RAGAS Evaluation...\n")

    dataset = EvaluationDataset.from_list(
        ragas_rows
    )

    evaluation = evaluate(
        dataset=dataset,
        metrics=[
            answer_relevancy,
            faithfulness,
            context_precision,
            context_recall
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )

    dataframe = evaluation.to_pandas()

    return dataframe


# ================================================================
# SAVE OUTPUTS
# ================================================================


def save_outputs(dataframe):

    print("\nSaving Outputs...\n")

    dataframe.to_json(
        OUTPUT_DIR / "metrics.json",
        orient="records",
        indent=4
    )

    dataframe.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    averages = {}

    numeric_columns = [
        "answer_relevancy",
        "faithfulness",
        "context_precision",
        "context_recall"
    ]

    for column in numeric_columns:

        averages[column] = round(
            float(dataframe[column].mean()),
            4
        )

    report = {

        "total_candidates":

            len(candidate_dataset),

        "total_internships":

            len(internship_dataset),

        "candidate_recommendation_tests":

            len(internship_dataset),

        "internship_recommendation_tests":

            len(candidate_dataset),

        "total_queries":

            len(results),

        "average_scores":

            averages
    }

    with open(
        OUTPUT_DIR / "ragas_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n===================================================")

    print("CampusRadar Evaluation Completed")

    print("===================================================\n")

    print(f"Candidates Tested              : {len(candidate_dataset)}")

    print(f"Internships Tested             : {len(internship_dataset)}")

    print(f"Total Recommendation Queries   : {len(results)}")

    print()

    for metric, score in averages.items():

        print(
            f"{metric:<25}: {score:.4f}"
        )

    print("\n===================================================")

    print("Generated Files")

    print("===================================================")

    print("results.json")

    print("metrics.json")

    print("metrics.csv")

    print("ragas_report.json")

    print("===================================================\n")


# ================================================================
# MAIN
# ================================================================


def main():

    print("\n==========================================")

    print("CampusRadar End-to-End Evaluation")

    print("==========================================\n")

    ingest_all()

    evaluate_candidate_recommendations()

    evaluate_internship_recommendations()

    dataframe = run_ragas()

    save_outputs(dataframe)

    print("Evaluation Finished Successfully.\n")


if __name__ == "__main__":

    main()