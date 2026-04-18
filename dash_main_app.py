import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, Input, Output, State
import dash_ag_grid as dag
import pandas as pd
import base64, io, re
import plotly.express as px
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_experimental.agents import create_pandas_dataframe_agent
import os
from dotenv import load_dotenv

load_dotenv(".env")

# Initialize Groq Model
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

groq_model = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

def get_fig_from_code(code):
    local_variables = {}
    # Safe execution environment
    safe_globals = {
        "pd": pd,
        "px": px,
        "print": print
    }
    try:
        exec(code, safe_globals, local_variables)
        return local_variables.get('fig')
    except Exception as e:
        print(f"Error executing code: {e}")
        return None

# Parse Upload file
def parse_contents(contents, filename):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        if 'csv' in filename:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        elif 'xls' in filename:
            df = pd.read_excel(io.BytesIO(decoded), engine='openpyxl')
        else:
            return html.Div("Unsupported file type"), None
    except Exception as e:
        return html.Div(['Error processing file:  ' + str(e)]), None
    
    grid = html.Div([
        html.H5(filename),
        dag.AgGrid(
            rowData=df.to_dict("records"),
            columnDefs=[{"field": i} for i in df.columns],
            defaultColDef={"filter": True, "sortable": True, "floatingFilter": True}
        ),
        html.Hr()
    ])
    return grid, df.to_dict('records')

# Initialize Dash App
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], suppress_callback_exceptions=True)

# Layout
app.layout = dbc.Container([
    dbc.NavbarSimple(brand="Unified AI Dashboard", color="primary", dark=True, className="mb-4"),
    dbc.Card([
        dbc.CardHeader(html.H4("Upload Your Data")),
        dbc.CardBody([
            dcc.Upload(
                id='upload-data',
                children=html.Div(['Drag and Drop or ', html.A('Select Files')]),
                style={
                    'width': '100%', 'height': '60px', 'lineHeight': '60px',
                    'borderWidth': '1px', 'borderStyle': 'dashed',
                    'borderRadius': '5px', 'textAlign': 'center', 'margin': '10px'
                }
            ),
            html.Div(id="output-grid")
        ])
    ], className="mb-4"),
    
    # 2-Column Layout
    dbc.Row([
        # Left Column: Insights
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Ask for Insights")),
                dbc.CardBody([
                    dbc.Input(id="insight-input", placeholder="Type your question...", type="text", className="mb-3"),
                    dbc.Button("Get Insights", id="insight-btn", color="primary", className="mb-3"),
                    dcc.Loading([
                        dbc.Alert(id="insight-output", color="info"),
                        html.Div(id="insight-code-output") # New div for code
                    ])
                ])
            ])
        ], width=6),
        
        # Right Column: Visualization
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Create Visualization")),
                dbc.CardBody([
                    dcc.Textarea(id='viz-input', style={'width': '100%', 'height': 100}, className="mb-3"),
                    dbc.Button('Generate Plot', id='viz-btn', color="success", className="mbc-3"),
                    dcc.Loading([
                        html.Div(id='viz-figure'),
                        dcc.Markdown(id='viz-content')
                    ])
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    # Stores
    dcc.Store(id='stored-data'),
    dcc.Store(id='stored-file-name'),
    dcc.Store(id='stored-figure'),
    
    html.Footer([
        html.P("Powered by Langchain + Plotly + Dash + Groq", style={"textAlign": "center", "color": "#888"})
    ])
], fluid=True)

# File Upload Callback
@app.callback(
    Output('output-grid', 'children'),
    Output('stored-data', 'data'),
    Output('stored-file-name', 'data'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_output(contents, filename):
    if contents is not None:
        grid, data = parse_contents(contents, filename)
        return grid, data, filename
    return None, None, None

# Insights Callback
@app.callback(
    Output('insight-output', 'children'),
    Output('insight-code-output', 'children'), # Output for code
    Input('insight-btn', 'n_clicks'),
    State('insight-input', 'value'),
    State('stored-data', 'data'),
    prevent_initial_call=True
)
def generate_insights(_, question, file_data):
    print(f"DEBUG: generate_insights called with question: {question}")
    if file_data is None:
        print("DEBUG: No file data")
        return dbc.Alert("Please upload a file first.", color="warning"), ""
    if not question:
        print("DEBUG: No question")
        return dbc.Alert("Please enter a question.", color="warning"), ""
    
    print("DEBUG: Creating DataFrame")
    df = pd.DataFrame(file_data)
    
    print("DEBUG: Creating Agent")
    # Create agent with return_intermediate_steps=True to capture code
    query_agent = create_pandas_dataframe_agent(
        llm=groq_model,
        df=df,
        verbose=True,
        allow_dangerous_code=True,
        max_iterations=15,
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )
    
    try:
        print("DEBUG: Invoking Agent")
        response = query_agent.invoke({"input": question})
        print("DEBUG: Agent Invoked Successfully")
        answer = response.get("output", "No output returned")
        intermediate_steps = response.get("intermediate_steps", [])
        
        # Extract code from intermediate steps
        code_snippets = []
        for step in intermediate_steps:
            # step is a tuple (AgentAction, observation)
            action = step[0]
            if hasattr(action, 'tool_input'):
                 # Clean up the code input
                code = action.tool_input
                if isinstance(code, str):
                    code = code.strip()
                    # Remove markdown code blocks if present
                    code = re.sub(r'^```python', '', code)
                    code = re.sub(r'^```', '', code)
                    code = re.sub(r'```$', '', code)
                    code_snippets.append(code.strip())

        formatted_code = "\n\n".join([f"```python\n{c}\n```" for c in code_snippets])
        
        return html.Div([
            html.H5("Insights"),
            dcc.Markdown(f"**Answer:**\n\n{answer}")
        ]), html.Div([
            html.H5("Generated Code"),
            dcc.Markdown(formatted_code)
        ], style={"marginTop": "20px", "padding": "10px", "backgroundColor": "#f8f9fa", "borderRadius": "5px"})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"DEBUG: Error in generate_insights: {e}")
        return dbc.Alert(f"Error: {str(e)}", color="danger"), ""

# Visualization Callback
@app.callback(
    Output('stored-figure', 'data'),
    Output('viz-figure', 'children'),
    Output('viz-content', 'children'),
    Input('viz-btn', 'n_clicks'),
    State('viz-input', 'value'),
    State('stored-data', 'data'),
    State('stored-file-name', 'data'),
    prevent_initial_call=True
)
def create_visualization(__, user_input, file_data, file_name):
    print(f"DEBUG: create_visualization called with input: {user_input}")
    if not file_data:
        print("DEBUG: No file data")
        return None, "", "Please upload data first."
        
    df = pd.DataFrame(file_data)
    df_5_rows = df.head()
    csv_string = df_5_rows.to_string(index=False)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a data visualization expert using Plotly Express. "
         "The data is provided as a dataframe named 'df'. "
         "Here are the first 5 rows:\n{data}\n"
         "Generate Python code to create a Plotly figure named 'fig' based on the user's request. "
         "Do NOT use fig.show(). Just create the 'fig' object. "
         "Return ONLY the Python code, wrapped in ```python ... ``` blocks."
         ),
         ("human", "{input}"),
    ])
    
    chain = prompt | groq_model
    
    try:
        response = chain.invoke(
            {
                "input": user_input,
                "data": csv_string
            },
        )
        result_output = response.content
        
        code_block_match = re.search(r'```(?:[Pp]ython)?(.*?)```', result_output, re.DOTALL)
        if code_block_match:
            code_block = code_block_match.group(1).strip()
            # Clean up potential fig.show()
            cleaned_code = re.sub(r'(?m)^\\s*fig\\.show\\(\\)\\s*$', '', code_block)
            
            # Execute code to get fig
            # We need to pass the full df to the execution environment
            local_variables = {}
            safe_globals = {"pd": pd, "px": px, "df": df}
            
            exec(cleaned_code, safe_globals, local_variables)
            fig = local_variables.get('fig')
            
            if fig:
                return fig.to_dict(), dcc.Graph(figure=fig), dcc.Markdown(f"**Generated Code:**\n```python\n{cleaned_code}\n```")
            else:
                return None, html.Div("No figure object created."), dcc.Markdown(f"**Generated Code (Failed to create fig):**\n```python\n{cleaned_code}\n```")
        else:
            return None, "", dcc.Markdown(f"**No code generated:**\n{result_output}")
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"DEBUG: Error in create_visualization: {e}")
        return None, html.Div(f"Error: {str(e)}"), ""

if __name__ == '__main__':
    app.run(debug=True, port=8050)