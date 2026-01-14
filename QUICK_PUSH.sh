#!/bin/bash
# Quick Push to GitHub
# ====================
# This script helps you push the project to GitHub

set -e

echo "=========================================="
echo "GenLOB-Diff - GitHub Push Helper"
echo "=========================================="
echo ""

# Check if remote already exists
if git remote get-url origin >/dev/null 2>&1; then
    echo "✓ Remote 'origin' already configured:"
    git remote get-url origin
    echo ""
    read -p "Push to existing remote? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 1
    fi
else
    echo "No remote repository configured."
    echo ""
    echo "Please enter your GitHub repository URL:"
    echo "Example: https://github.com/moderncavemann/GenLOB-Diff.git"
    echo "     or: git@github.com:moderncavemann/GenLOB-Diff.git"
    echo ""
    read -p "Repository URL: " REPO_URL

    if [ -z "$REPO_URL" ]; then
        echo "Error: Repository URL cannot be empty"
        exit 1
    fi

    echo ""
    echo "Adding remote repository..."
    git remote add origin "$REPO_URL"
    echo "✓ Remote added successfully"
fi

echo ""
echo "Current status:"
git status
echo ""

echo "Pushing to GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Successfully pushed to GitHub!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "1. Visit your GitHub repository"
    echo "2. Add repository description and topics"
    echo "3. (Optional) Upload model checkpoints to Releases"
    echo ""
    echo "Repository details:"
    git remote get-url origin
else
    echo ""
    echo "=========================================="
    echo "✗ Push failed"
    echo "=========================================="
    echo ""
    echo "Common issues:"
    echo "1. Check your GitHub credentials"
    echo "2. Verify repository URL is correct"
    echo "3. Ensure you have push permissions"
    echo ""
    echo "For detailed help, see GITHUB_SETUP.md"
fi
