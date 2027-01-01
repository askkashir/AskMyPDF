# Contributing to AskMyPDF

Thank you for your interest in contributing to this project! We welcome contributions from everyone.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/your-username/AskMyPDF.git
   cd AskMyPDF
   ```
3. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Run `python -m unittest discover -s tests -v`. The tests need no API key.
5. For a manual Gemini check, copy `.env.example` to `.env` and add your key. Use only synthetic or public documents for testing.

## Development Guidelines

### Code Style
- Follow PEP 8 Python style guidelines
- Use meaningful variable and function names
- Add docstrings to classes and functions
- Keep functions focused and concise

### Making Changes

1. Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and test them thoroughly

3. Commit your changes with a clear message:
   ```bash
   git commit -m "Add: brief description of your changes"
   ```

4. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

5. Create a Pull Request on GitHub

### Commit Message Format

Use the following format for commit messages:
- `Add:` for new features
- `Fix:` for bug fixes
- `Update:` for updates to existing features
- `Remove:` for removing code or features
- `Docs:` for documentation changes

### Testing

- Test your changes with different PDF documents
- Ensure the RAG system works correctly after your modifications
- Test edge cases and error handling

## Types of Contributions

### Bug Reports
- Use the GitHub issue tracker
- Include steps to reproduce the bug
- Provide system information (OS, Python version, etc.)
- Include error messages and logs

### Feature Requests
- Open an issue to discuss the feature first
- Explain the use case and benefits
- Consider backward compatibility

### Code Contributions
- Bug fixes
- New features
- Performance improvements
- Documentation improvements
- Code refactoring

## Areas for Contribution

- **Frontend Development**: Create web interfaces (Streamlit, Flask, FastAPI)
- **Model Integration**: Add support for other LLM providers
- **Document Processing**: Support for more file formats
- **Performance**: Optimize retrieval and processing speed
- **Testing**: Add unit tests and integration tests
- **Documentation**: Improve README, add tutorials
- **Error Handling**: Better error messages and recovery

## Code Review Process

1. All submissions require review before merging
2. Reviewers will check for:
   - Code quality and style
   - Functionality and correctness
   - Documentation completeness
   - Test coverage

## Questions?

If you have questions about contributing, please:
- Open an issue for discussion
- Check existing issues and pull requests
- Review the README.md for project overview

Thank you for contributing!