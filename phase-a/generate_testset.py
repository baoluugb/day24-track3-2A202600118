import argparse
import math
from pathlib import Path

from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import (
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
    SingleHopSpecificQuerySynthesizer,
)
from ragas.testset.transforms import default_transforms
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic test set with RAGAS testset generator."
    )
    parser.add_argument("--docs-dir", default="docs",
                        help="Directory with source docs")
    parser.add_argument("--glob", default="**/*.md", help="Glob for documents")
    parser.add_argument(
        "--output", default="phase-a/testset_v1.csv", help="Output CSV path")
    parser.add_argument("--test-size", type=int, default=50,
                        help="Number of questions")
    parser.add_argument("--simple", type=float, default=0.5,
                        help="Share of simple questions")
    parser.add_argument("--reasoning", type=float,
                        default=0.25, help="Share of reasoning questions")
    parser.add_argument(
        "--multi-context", type=float, default=0.25, help="Share of multi-context questions"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="Chunk size for splitting"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=200, help="Chunk overlap for splitting"
    )
    parser.add_argument(
        "--no-split", action="store_true", help="Disable document splitting"
    )
    parser.add_argument(
        "--generator-model", default="gpt-4o-mini", help="LLM for question generation"
    )
    parser.add_argument(
        "--critic-model",
        default="gpt-4o-mini",
        help="Unused in ragas 0.2.9 (kept for compatibility)",
    )
    parser.add_argument(
        "--embedding-model", default="text-embedding-3-small", help="Embedding model"
    )
    return parser.parse_args()


def validate_distribution(simple_share: float, reasoning_share: float, multi_share: float) -> None:
    total = simple_share + reasoning_share + multi_share
    if not math.isclose(total, 1.0, rel_tol=1e-3):
        raise ValueError(
            f"Distribution must sum to 1.0. Got {total:.3f} from {simple_share}, {reasoning_share}, {multi_share}."
        )


def load_documents(args: argparse.Namespace):
    docs_dir = Path(args.docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    loader = DirectoryLoader(
        str(docs_dir),
        glob=args.glob,
        show_progress=True,
        loader_cls=TextLoader,
    )
    documents = loader.load()

    if args.no_split:
        return documents

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )
    return splitter.split_documents(documents)


def main() -> None:
    args = parse_args()
    validate_distribution(args.simple, args.reasoning, args.multi_context)

    documents = load_documents(args)

    llm = ChatOpenAI(model=args.generator_model)
    embeddings = OpenAIEmbeddings(model=args.embedding_model)

    generator = TestsetGenerator.from_langchain(
        llm=llm,
        embedding_model=embeddings,
    )

    transforms = default_transforms(documents, llm, embeddings)
    query_distribution = [
        (SingleHopSpecificQuerySynthesizer(llm=llm), args.simple),
        (MultiHopAbstractQuerySynthesizer(llm=llm), args.reasoning),
        (MultiHopSpecificQuerySynthesizer(llm=llm), args.multi_context),
    ]

    testset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=args.test_size,
        transforms=transforms,
        query_distribution=query_distribution,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    testset.to_pandas().to_csv(output_path, index=False)
    print(f"Saved test set to {output_path}")


if __name__ == "__main__":
    main()
