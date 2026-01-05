#!/usr/bin/env python
"""
Command-line interface for Vetted.ai LangGraph Assessment Engine
Enables standalone assessment execution without UI dependency
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from langgraph_agents import (
    CandidateAssessmentState,
    LangGraphAgents,
    ProjectAnalysisState,
)


def setup_cli_logger(verbose: bool = False) -> None:
    """Setup CLI logging configuration.

    Args:
        verbose: Enable DEBUG level logging if True
    """
    import logging

    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    )


def assess_single_project(
    repo_url: str,
    project_id: Optional[str] = None,
    output_file: Optional[str] = None
) -> dict:
    """Assess a single project repository.

    Args:
        repo_url: Repository URL to assess
        project_id: Optional project identifier
        output_file: Optional file to save results JSON

    Returns:
        Assessment results as dictionary
    """
    import logging

    logger = logging.getLogger(__name__)
    logger.info(f"Starting assessment for: {repo_url}")

    try:
        # Initialize agents
        agents = LangGraphAgents()

        # Create project state
        project_state = ProjectAnalysisState(
            project_id=project_id or f"project_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            repo_url=repo_url,
            docs=[]
        )

        logger.info(f"Phase 1/6: Architect analysis")
        project_state = agents.architect_node(project_state)

        logger.info(f"Phase 2/6: Detective questions")
        project_state = agents.detective_node(project_state)

        logger.info(f"Phase 3/6: Analyst evidence")
        project_state = agents.analyst_node(project_state)

        logger.info(f"Phase 4/6: Reporter findings")
        project_state = agents.reporter_node(project_state)

        logger.info(f"Phase 5/6: Biographer synthesis")
        project_state = agents.biographer_node(project_state)

        logger.info(f"Phase 6/6: Encoder extraction")
        project_state = agents.encoder_node(project_state)

        # Prepare output
        result = {
            "status": "success",
            "project_id": project_state.project_id,
            "repo_url": repo_url,
            "blueprint": project_state.blueprint,
            "questions": project_state.questions,
            "evidence": project_state.evidence,
            "report": project_state.report,
            "encoded_data": project_state.encoded_data,
            "timestamp": datetime.now().isoformat()
        }

        # Save if output file specified
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Results saved to: {output_file}")

        logger.info("✅ Assessment complete")
        return result

    except Exception as e:
        logger.error(f"Assessment failed: {e}", exc_info=True)
        return {
            "status": "error",
            "error": str(e),
            "repo_url": repo_url,
            "timestamp": datetime.now().isoformat()
        }


def assess_multiple_projects(
    repo_urls: List[str],
    candidate_id: Optional[str] = None,
    output_file: Optional[str] = None,
    sequential: bool = True
) -> dict:
    """Assess multiple project repositories for a candidate.

    Args:
        repo_urls: List of repository URLs
        candidate_id: Optional candidate identifier
        output_file: Optional file to save results JSON
        sequential: Process sequentially (True) or in parallel (False)

    Returns:
        Assessment results for all projects
    """
    import logging

    logger = logging.getLogger(__name__)
    logger.info(f"Starting batch assessment for {len(repo_urls)} repositories")

    try:
        # Initialize agents
        agents = LangGraphAgents()

        # Create candidate state
        candidate_state = CandidateAssessmentState(
            candidate_id=candidate_id or f"candidate_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            repo_urls=repo_urls
        )

        # Process each project
        for idx, repo_url in enumerate(repo_urls, 1):
            logger.info(
                f"Processing project {idx}/{len(repo_urls)}: {repo_url}")

            # Create project state
            project_state = ProjectAnalysisState(
                project_id=f"project_{idx}",
                repo_url=repo_url,
                docs=[]
            )

            # Run through all agents
            project_state = agents.architect_node(project_state)
            project_state = agents.detective_node(project_state)
            project_state = agents.analyst_node(project_state)
            project_state = agents.reporter_node(project_state)
            project_state = agents.biographer_node(project_state)
            project_state = agents.encoder_node(project_state)

            candidate_state.projects.append(project_state)

        # Generate biography across all projects
        logger.info("Generating comprehensive biography")
        candidate_state = agents.biographer_node(candidate_state)

        # Prepare output
        result = {
            "status": "success",
            "candidate_id": candidate_state.candidate_id,
            "projects": [
                {
                    "project_id": p.project_id,
                    "repo_url": p.repo_url,
                    "blueprint": p.blueprint,
                    "report": p.report,
                    "encoded_data": p.encoded_data
                }
                for p in candidate_state.projects
            ],
            "biography": candidate_state.biography,
            "final_report": candidate_state.final_report,
            "timestamp": datetime.now().isoformat()
        }

        # Save if output file specified
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Results saved to: {output_file}")

        logger.info(
            f"✅ Batch assessment complete for {len(repo_urls)} projects")
        return result

    except Exception as e:
        logger.error(f"Batch assessment failed: {e}", exc_info=True)
        return {
            "status": "error",
            "error": str(e),
            "candidate_id": candidate_id,
            "timestamp": datetime.now().isoformat()
        }


def validate_repo_urls(repo_urls: List[str]) -> bool:
    """Validate repository URLs format.

    Args:
        repo_urls: List of repository URLs

    Returns:
        True if all URLs are valid
    """
    import re

    github_pattern = re.compile(r'https://github\.com/[\w\-]+/[\w\-\.]+/?')

    for url in repo_urls:
        if not github_pattern.match(url):
            return False
    return True


def main() -> int:
    """Main CLI entry point.

    Returns:
        Exit code (0 for success, 1 for error)
    """
    parser = argparse.ArgumentParser(
        description="Vetted.ai Assessment Engine - Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Assess single repository
  python cli.py --repo https://github.com/user/project

  # Assess multiple repositories
  python cli.py --batch https://github.com/user/project1 \\
                       https://github.com/user/project2 \\
                       https://github.com/user/project3

  # Save results to file
  python cli.py --repo https://github.com/user/project \\
                --output results.json

  # Verbose logging
  python cli.py --repo https://github.com/user/project --verbose

  # Batch assessment with candidate ID
  python cli.py --batch https://github.com/user/project1 \\
                        https://github.com/user/project2 \\
                --candidate john_doe \\
                --output assessment.json
        """
    )

    # Create mutually exclusive group for repo input
    repo_group = parser.add_mutually_exclusive_group(required=True)
    repo_group.add_argument(
        '--repo',
        type=str,
        help='Single repository URL to assess'
    )
    repo_group.add_argument(
        '--batch',
        nargs='+',
        help='Multiple repository URLs for batch assessment'
    )
    repo_group.add_argument(
        '--file',
        type=str,
        help='JSON file with repository URLs (one per line or JSON array)'
    )

    # Optional arguments
    parser.add_argument(
        '--candidate',
        type=str,
        help='Candidate identifier'
    )
    parser.add_argument(
        '--project',
        type=str,
        help='Project identifier (for single repo mode)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output file for results (JSON format)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )

    args = parser.parse_args()

    # Setup logging
    setup_cli_logger(verbose=args.verbose)
    logger = __import__('logging').getLogger(__name__)

    try:
        # Single repository assessment
        if args.repo:
            logger.info(f"Single repo assessment mode")
            result = assess_single_project(
                repo_url=args.repo,
                project_id=args.project,
                output_file=args.output
            )

            if result.get('status') == 'success':
                print(json.dumps(result, indent=2))
                return 0
            else:
                print(json.dumps(result, indent=2), file=sys.stderr)
                return 1

        # Batch assessment from command line
        elif args.batch:
            logger.info(f"Batch assessment mode: {len(args.batch)} repos")

            if not validate_repo_urls(args.batch):
                logger.error("Invalid repository URL format")
                return 1

            result = assess_multiple_projects(
                repo_urls=args.batch,
                candidate_id=args.candidate,
                output_file=args.output
            )

            if result.get('status') == 'success':
                print(json.dumps(result, indent=2))
                return 0
            else:
                print(json.dumps(result, indent=2), file=sys.stderr)
                return 1

        # Batch assessment from file
        elif args.file:
            logger.info(f"Loading repositories from file: {args.file}")

            try:
                with open(args.file, 'r') as f:
                    content = f.read().strip()

                # Try JSON array format first
                try:
                    repo_urls = json.loads(content)
                    if not isinstance(repo_urls, list):
                        raise ValueError(
                            "File must contain JSON array of URLs")
                except json.JSONDecodeError:
                    # Fall back to newline-separated format
                    repo_urls = [url.strip()
                                 for url in content.split('\n') if url.strip()]

                if not repo_urls:
                    logger.error("No repository URLs found in file")
                    return 1

                logger.info(f"Found {len(repo_urls)} repositories")

                if not validate_repo_urls(repo_urls):
                    logger.error("Invalid repository URL format in file")
                    return 1

                result = assess_multiple_projects(
                    repo_urls=repo_urls,
                    candidate_id=args.candidate,
                    output_file=args.output
                )

                if result.get('status') == 'success':
                    print(json.dumps(result, indent=2))
                    return 0
                else:
                    print(json.dumps(result, indent=2), file=sys.stderr)
                    return 1

            except FileNotFoundError:
                logger.error(f"File not found: {args.file}")
                return 1
            except Exception as e:
                logger.error(f"Error reading file: {e}")
                return 1

    except KeyboardInterrupt:
        logger.info("Assessment interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
