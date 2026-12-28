#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import subprocess
from collections import Counter
from html import escape
from docutils import nodes
from sphinx import addnodes
from pybtex.database import parse_file
from pygments.lexer import RegexLexer
from pygments.token import Comment, Name, Number, Text
from sphinx.environment.adapters.toctree import TocTree

project = 'GPUMD'
author = 'The GPUMD developer team'
copyright = '2023'
site_url = 'https://gpumd.org'

version = ''
if len(version) == 0:
    process = subprocess.Popen(['git', 'tag'], stdout=subprocess.PIPE)
    stdout, _ = process.communicate()
    versions = [s for s in stdout.decode().split('\n') if len(s)]
    if len(versions) > 0:
        version = versions[-1]
    else:
        version = 'unknown'

extensions = [
    'sphinx_sitemap',
    'sphinx.ext.mathjax',
    'sphinxcontrib.bibtex',
    'sphinx_tabs.tabs']
bibtex_bibfiles = ['publications.bib']

templates_path = ['_templates']
source_suffix = '.rst'
master_doc = 'index'
pygments_style = 'sphinx'

html_logo = "_static/logo.png"
html_favicon = "_static/logo.ico"
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_context = {
    'current_version': version,
    'versions':
        [('latest release',
          '{}'.format(site_url)),
         ('development version',
          '{}/dev'.format(site_url))]}
htmlhelp_basename = 'GPUMDdoc'

# Options for LaTeX output
_PREAMBLE = r"""
\setcounter{tocdepth}{2}
\addto\captionsenglish{\renewcommand{\contentsname}{Contents}}
\hypersetup{allcolors=blue}
\usepackage{amsmath,amssymb}
\renewcommand{\vec}[1]{\boldsymbol{#1}}
\DeclareMathOperator*{\argmin}{\arg\!\min}
"""

latex_logo = html_logo
latex_elements = {
    'preamble': _PREAMBLE,
    'maketitle': r"""
\makeatletter
\hypersetup{pageanchor=false,pdftitle={\@title},pdfauthor={\@author}}
\begin{titlepage}
\centering\sffamily
\ifdefined\IfFontExistsTF\IfFontExistsTF{Lato}{\fontspec{Lato}}{}\fi
\definecolor{navy}{HTML}{183550}
\definecolor{slate}{HTML}{405B73}
\color{navy}
\vspace*{0.01\paperheight}
\includegraphics[width=0.30\paperwidth]{logo.png}\par
\vspace{0.03\paperheight}
{\fontsize{56}{64}\selectfont\bfseries GPUMD\par}
{\color{slate}\LARGE Graphics Processing Units Molecular Dynamics\par}
\vspace{0.035\paperheight}
{\color{slate}\rule{0.10\paperwidth}{0.7pt}\par}
\vspace{0.03\paperheight}
{\fontsize{28}{34}\selectfont\bfseries User Manual\par}
{\color{slate}\Large \version\par}
\vfill
{\Large\bfseries \@author\par}
{\color{slate}\large \@date\par}
\vspace*{0.035\paperheight}
\end{titlepage}
\cleardoublepage
\hypersetup{pageanchor=true}
\makeatother
""",
}
latex_documents = [
    (master_doc, 'GPUMD.tex', 'GPUMD User Manual',
     'The GPUMD Developer Team', 'manual', True),
]


# Options for manual page output
man_pages = [
    (master_doc, 'GPUMD', 'GPUMD documentation', [author], 1)
]


# Options for Texinfo output
texinfo_documents = [
    (master_doc, 'GPUMD', 'GPUMD documentation',
     author, 'GPUMD documentation', 'GPUMD', 'Miscellaneous'),
]


html_css_files = [
    'custom.css',
]


def add_publication_counts(app, doctree):
    if app.env.docname != 'publications':
        return
    bibfile = os.path.join(app.srcdir, 'publications.bib')
    app.env.note_dependency(bibfile)
    counts = Counter(entry.fields.get('year') for entry in parse_file(bibfile).entries.values())
    for title in doctree.findall(nodes.title):
        year = title.astext()
        if re.fullmatch(r'\d{4}', year):
            count = counts[year]
            label = 'publication' if count == 1 else 'publications'
            title += nodes.Text(f' ({count} {label})')


def attach_potential_pages(app, doctree):
    if app.env.docname != 'gpumd/input_parameters/potential':
        return
    page = next(doctree.findall(nodes.section))
    for tree in list(doctree.findall(addnodes.toctree)):
        wrapper = tree.parent
        wrapper.parent.remove(wrapper)
        page.append(wrapper)


def remove_latex_empty_chapters(app, doctree, docname):
    if app.builder.format != 'latex':
        return
    for node in list(doctree.findall(addnodes.start_of_file)):
        if node['docname'] in ('bibliography', 'genindex'):
            node.parent.remove(node)


def prepare_input_keywords(app, env):
    app.input_commands = {}
    app.input_groups = {}
    for index, pages in env.toctree_includes.items():
        if not index.endswith('/input_parameters/index'):
            continue
        tree = env.get_doctree(index)
        titles = [node.astext() for node in tree.findall(nodes.rubric)]
        sizes = [len(node['entries']) for node in tree.findall(addnodes.toctree)]
        if len(titles) == len(sizes):
            app.input_groups[index.rsplit('/', 1)[0]] = list(zip(titles, sizes))

        program = index.split('/')[0]
        names = {env.titles[page][0].astext() for page in pages if page in env.titles}
        command = r'^[ \t]*(?:' + '|'.join(map(re.escape, sorted(names))) + r')(?=\s|$)'
        app.input_commands[program] = re.compile(command, re.MULTILINE)

        class InputLexer(RegexLexer):
            tokens = {'root': [
                (command, Name.Function),
                (r'#.*', Comment),
                (r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?=\s|$)', Number),
                (r'[ \t]+|\n|\S+', Text),
            ]}

        app.add_lexer(program + '-input', InputLexer)


def highlight_input(app, doctree, docname):
    program = docname.split('/')[0]
    command = app.input_commands.get(program)
    if not command or docname.startswith('nep/output_files/'):
        return
    for block in doctree.findall(nodes.literal_block):
        language = block.get('language', 'default')
        if language in ('default', 'text', 'none', 'rst') and command.search(block.astext()):
            block['language'] = program + '-input'


def group_input_keywords(app, page, template, context, doctree):
    groups = app.input_groups.get(page.rpartition('/')[0])
    if not groups:
        return

    def toctree(**options):
        tree = TocTree(app.env).get_toctree_for(page, app.builder, **options)
        if not tree:
            return ''
        entries = [node for node in tree.findall(nodes.list_item)
                   if 'toctree-l3' in node['classes']]
        if entries and len(entries) == sum(size for _, size in groups):
            menu = entries[0].parent
            menu[:] = []
            for title, size in groups:
                links = entries[:size]
                del entries[:size]
                opened = ' open' if any('current' in li['classes'] for li in links) else ''
                start = f'<details{opened}><summary>{escape(title)}</summary>'
                menu += nodes.list_item(
                    '', nodes.raw('', start, format='html'), nodes.bullet_list('', *links),
                    nodes.raw('', '</details>', format='html'))
        return app.builder.render_partial(tree)['fragment']

    context['toctree'] = toctree


def setup_html(app):
    if app.builder.name == 'html':
        app.connect('env-updated', prepare_input_keywords)
        app.connect('doctree-resolved', highlight_input)
        app.connect('html-page-context', group_input_keywords)


def setup(app):
    app.connect('doctree-read', add_publication_counts, priority=400)
    app.connect('doctree-read', attach_potential_pages, priority=400)
    app.connect('doctree-resolved', remove_latex_empty_chapters)
    app.connect('builder-inited', setup_html)
